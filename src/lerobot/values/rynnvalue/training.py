"""Distributed deterministic prefix sampling and validation for RynnValue."""

import logging
import math
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader

from lerobot.policies.factory import make_policy
from lerobot.utils.random_utils import load_rng_state, save_rng_state
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)

from .processor_rynnvalue import Prefixes, collate, model_inputs


def split(ids, cfg, seed):
    ids = sorted(ids)
    if not ids:
        raise ValueError("No successful training episodes")
    if cfg.val_episodes is None:
        n = min(len(ids) - 1, math.ceil(len(ids) * cfg.val_fraction))
        val = set(np.random.default_rng(seed).permutation(ids)[:n])
    else:
        val = set(cfg.val_episodes)
    if val - set(ids) or len(val) == len(ids):
        raise ValueError("Invalid validation split")
    return sorted(set(ids) - val), sorted(val)


def schedule(rows, ids, cfg, seed, start, stop, world, rank):
    sizes = [
        min(cfg.prefixes_per_episode, len(rows[i])) if cfg.sampling == "episode" else len(rows[i])
        for i in ids
    ]
    total = sum(sizes)
    for epoch in range(start // total, (stop - 1) // total + 1):
        rng = np.random.default_rng([seed, epoch])
        samples = np.concatenate(
            [rng.choice(rows[i], size=n, replace=False) for i, n in zip(ids, sizes, strict=True)]
        )
        rng.shuffle(samples)
        left = max(0, start - epoch * total)
        left += (rank - left - epoch * total) % world
        yield from samples[left : min(total, stop - epoch * total) : world]


@torch.no_grad()
def validate(model, loader, accelerator):
    model.eval()
    sums = torch.zeros(5, dtype=torch.float64, device=accelerator.device)
    for batch in loader:
        inputs = {k: v.to(accelerator.device, non_blocking=True) for k, v in model_inputs(batch).items()}
        out = model.net(**inputs, use_cache=False)
        pred = out.value.pred_value.float().reshape(len(batch["index"]), -1)[:, -1]
        delta = pred - inputs["value"].reshape(len(pred), -1)[:, -1]
        sums[0] += out.value.loss.mean() * len(pred)
        sums[1] += out.relative.loss.mean() * len(pred)
        sums[2] += delta.abs().sum()
        sums[3] += delta.square().sum()
        sums[4] += len(pred)
    model.train()
    a, b, mae, mse, n = accelerator.reduce(sums, reduction="sum").tolist()
    if not n or not math.isfinite(a + b + mae + mse):
        raise FloatingPointError("Invalid validation results")
    return {
        "val_loss": (a + model.config.relative_weight * b) / n,
        "val_absolute": a / n,
        "val_relative": b / n,
        "val_mae": mae / n,
        "val_rmse": math.sqrt(mse / n),
    }


def train(cfg, dataset, accelerator, logger):
    v = cfg.value
    device = accelerator.device
    v.device = device.type
    rank, world = accelerator.process_index, accelerator.num_processes
    seed = cfg.seed or 0
    ds = Prefixes(dataset, v, cfg.targets.success_field, training=True)
    ids, val = split(ds.success, v, seed)
    logging.info("RynnValue training episodes %s, validation %s", ids, val)
    model = make_policy(cfg=v, ds_meta=dataset.meta, rename_map=cfg.rename_map)
    opt = cfg.optimizer.build(model.get_optim_params())
    scheduler = cfg.scheduler.build(opt, cfg.steps)
    start = 0
    if cfg.resume:
        start, opt, scheduler = load_training_state(cfg.checkpoint_path, opt, scheduler)
    model, opt = accelerator.prepare(model, opt)
    raw = accelerator.unwrap_model(model)
    model.train()
    total_batch = cfg.batch_size * world * v.accumulation_steps
    samples = schedule(ds.rows, ids, v, seed, start * total_batch, cfg.steps * total_batch, world, rank)
    options = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate,
    }
    # A generator is not a sized sampler. Supply a fresh iterator for the sole pass.
    loader = iter(DataLoader(ds, sampler=samples, generator=torch.Generator().manual_seed(seed), **options))
    held = [
        i
        for ep in val
        for i in ds.rows[ep][np.unique(np.linspace(0, len(ds.rows[ep]) - 1, 10, dtype=int)[1:-1])]
    ]
    validation = DataLoader(
        ds, sampler=held[rank::world], generator=torch.Generator().manual_seed(seed), **options
    )
    every = v.val_every if v.val_every is not None else max(1, round(cfg.steps * v.val_progress))
    if cfg.resume:
        load_rng_state(cfg.checkpoint_path / "training_state" / f"rank-{rank}")
    else:
        torch.manual_seed(seed + rank)
    for step in range(start + 1, cfg.steps + 1):
        begin = time.monotonic()
        opt.zero_grad()
        sums = torch.zeros(3, device=device)
        for j in range(v.accumulation_steps):
            batch = next(loader)
            inputs = {k: t.to(device, non_blocking=True) for k, t in model_inputs(batch).items()}
            with accelerator.no_sync(model) if j + 1 < v.accumulation_steps else nullcontext():
                loss, parts = model(inputs)
                accelerator.backward(loss / v.accumulation_steps)
            sums += (
                torch.stack((loss.detach(), parts["absolute_loss"], parts["relative_loss"]))
                / v.accumulation_steps
            )
        norm = accelerator.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip_norm or float("inf"))
        metrics = accelerator.reduce(torch.cat([sums, norm.float().reshape(1)]), reduction="mean")
        if v.check_finite and not torch.isfinite(metrics).all():
            logging.error("Nonfinite update %s, rank %s, last batch indices %s", step, rank, batch["index"])
            raise FloatingPointError(f"Aborted before optimizer step {step}")
        lr = opt.param_groups[0]["lr"]
        opt.step()
        scheduler.step()
        report = step == cfg.steps or (cfg.log_freq and step % cfg.log_freq == 0)
        evaluate = bool(val and every and (step % every == 0 or step == cfg.steps))
        if report or evaluate:
            record = dict(
                zip(["loss", "absolute_loss", "relative_loss", "grad_norm"], metrics.tolist(), strict=True)
            )
            record.update(lr=lr, samples_s=total_batch / (time.monotonic() - begin))
            if device.type == "cuda":
                record["peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
            if evaluate:
                record.update(validate(raw, validation, accelerator))
            if accelerator.is_main_process:
                logging.info("step %d %s", step, record)
                if logger:
                    logger.log_dict(record, step)
        if cfg.save_checkpoint and (step == cfg.steps or (cfg.save_freq and step % cfg.save_freq == 0)):
            path = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
            if accelerator.is_main_process:
                save_checkpoint(path, step, cfg, raw, opt, scheduler)
            accelerator.wait_for_everyone()
            rng = path / "training_state" / f"rank-{rank}"
            rng.mkdir(exist_ok=True)
            save_rng_state(rng)
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                update_last_checkpoint(path)
                if logger:
                    logger.log_policy(path)
    accelerator.wait_for_everyone()
    accelerator.end_training()
