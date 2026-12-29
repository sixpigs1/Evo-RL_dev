"""Convert predicted remaining seconds to positive-is-better ACP advantages."""

import logging

import numpy as np

from .processor_rynnvalue import episode_costs


def label(prefixes, predictions, interventions, cfg):
    values = np.array(predictions, dtype=np.float32, copy=True)
    advantages = np.zeros_like(values)
    valid = np.zeros(len(values), dtype=bool)
    radius = cfg.smoothing_window // 2
    for episode, rows in prefixes.rows.items():
        cost = values[rows]
        if radius:
            cost = np.convolve(
                np.pad(cost, radius, mode="edge"),
                np.ones(cfg.smoothing_window) / cfg.smoothing_window,
                mode="valid",
            )
            values[rows] = cost
        end = len(rows) - 1
        t = np.arange(end)
        u = np.minimum(t + cfg.n_step, end)
        future = cost[u]
        if episode in prefixes.success:
            future[u == end] = 0
        returns = episode_costs(prefixes.flags[rows], prefixes.penalty)
        advantages[rows[:-1]] = cost[t] - future - (returns[t] - returns[u]) / prefixes.fps
        valid[rows[:-1]] = True
    if not valid.any() or not np.isfinite(advantages).all():
        raise ValueError("Expected finite advantages and at least one transition")
    forced = (interventions.reshape(-1) > 0) & cfg.force_intervention_positive
    positive = forced.copy()
    groups = prefixes.tasks if cfg.threshold_scope == "task" else np.zeros_like(valid)
    for group in np.unique(groups):
        eligible = valid & (groups == group)
        candidates = np.flatnonzero(eligible & ~forced)
        if cfg.include_forced_in_ratio:
            count = round(cfg.positive_ratio * int(eligible.sum())) - int((forced & eligible).sum())
            if count < 0:
                logging.warning("Forced interventions exceed the positive quota for group %s", group)
        else:
            count = round(cfg.positive_ratio * len(candidates))
        order = np.argsort(-advantages[candidates], kind="stable")
        positive[candidates[order[: max(count, 0)]]] = True
    return values, advantages, positive.astype(np.int64), valid
