"""Trainable value heads and optional language adapters on a frozen RynnValue base."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional

from lerobot.policies.pretrained import PreTrainedPolicy

from .configuration_rynnvalue import RynnValueConfig


class LoRA(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, cfg.lora_rank, bias=False, dtype=torch.float32)
        self.b = nn.Linear(cfg.lora_rank, base.out_features, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.b.weight)
        self.dropout = nn.Dropout(cfg.lora_dropout)
        self.scale = cfg.lora_alpha / cfg.lora_rank

    def forward(self, x):
        z = functional.linear(self.dropout(x), self.a.weight.to(x.dtype))
        return self.base(x) + self.scale * functional.linear(z, self.b.weight.to(x.dtype))


def _float_inputs(module, inputs):
    return (inputs[0].float(), *inputs[1:])


def load_backbone(cfg):
    from transformers import AutoConfig, AutoModel

    opts = {"revision": cfg.revision, "trust_remote_code": cfg.trust_remote_code}
    base = AutoConfig.from_pretrained(cfg.model_id, **opts)
    # Keep workers and future adapter reloads on the same Hub snapshot.
    if getattr(base, "_commit_hash", None) and not Path(cfg.model_id).is_dir():
        cfg.revision = opts["revision"] = base._commit_hash
    base._attn_implementation = "pred_slot_isolated_eager"
    base.text_config.use_cache = False
    return AutoModel.from_pretrained(cfg.model_id, config=base, dtype=getattr(torch, cfg.dtype), **opts)


class RynnValuePolicy(PreTrainedPolicy):
    config_class = RynnValueConfig
    name = "rynnvalue"

    def __init__(self, config, **kwargs):
        super().__init__(config)
        self.net = load_backbone(config).requires_grad_(False)
        if config.mode == "lora":
            lm = self.net.model.language_model
            for layer in lm.layers:
                for block, names in [
                    (layer.self_attn, "q_proj k_proj v_proj o_proj"),
                    (layer.mlp, "gate_proj up_proj down_proj"),
                ]:
                    for name in names.split():
                        setattr(block, name, LoRA(getattr(block, name), config))
            if config.gradient_checkpointing:
                lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.net.value_heads.float().requires_grad_(True)
        self.net.relative_value_head.float().requires_grad_(True)
        for head in [*self.net.value_heads, self.net.relative_value_head]:
            head.register_forward_pre_hook(_float_inputs)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        if mode:
            self.net.value_heads.train()
            self.net.relative_value_head.train()
            if self.config.mode == "lora":
                self.net.model.language_model.train()
        return self

    def get_optim_params(self):
        groups = [
            {
                "params": [
                    p for h in (self.net.value_heads, self.net.relative_value_head) for p in h.parameters()
                ],
                "lr": self.config.head_lr,
            }
        ]
        if self.config.mode == "lora":
            groups.append(
                {
                    "params": [p for p in self.net.model.language_model.parameters() if p.requires_grad],
                    "lr": self.config.lora_lr,
                }
            )
        return groups

    def forward(self, batch):
        out = self.net(**batch, use_cache=False)
        absolute = out.value.loss.mean()
        relative = out.relative.loss.mean()
        return absolute + self.config.relative_weight * relative, {
            "absolute_loss": absolute.detach(),
            "relative_loss": relative.detach(),
        }

    @torch.no_grad()
    def predict_value(self, batch):
        inputs = {k: v for k, v in batch.items() if k not in ("value", "relative_value")}
        pred = self.net(**inputs, use_cache=False).value.pred_value
        return pred.reshape(len(inputs["input_ids"]), self.config.history_frames)[:, -1].float()

    def _save_pretrained(self, save_directory: Path):
        self.config.save_pretrained(save_directory)
        save_file(
            {k: v.detach().contiguous() for k, v in self.named_parameters() if v.requires_grad},
            str(save_directory / "model.safetensors"),
        )

    @classmethod
    def _load_as_safetensor(cls, model, model_file, map_location, strict):
        state = load_file(str(model_file), device="cpu")
        if set(state) != {k for k, v in model.named_parameters() if v.requires_grad}:
            raise ValueError("RynnValue adapter does not match the configured backbone and tuning mode")
        model.load_state_dict(state, strict=False)
        return model

    def reset(self):
        pass

    def select_action(self, *args, **kwargs):
        raise NotImplementedError("Use predict_value for value models")

    predict_action_chunk = select_action
