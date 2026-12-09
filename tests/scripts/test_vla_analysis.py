import json
from argparse import Namespace

import numpy as np
import pandas as pd

from lerobot.scripts import lerobot_vla_analysis


def test_action_diagnostics_excludes_masked_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(lerobot_vla_analysis, "_episode_lengths", lambda _: {0: 5})
    predictions = tmp_path / "predictions.npz"
    np.savez(
        predictions, truth=np.zeros((1, 2, 1)), valid=np.array([[True, False]]),
        checkpoint_0=np.array([[[2.0], [1000.0]]]),
    )
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({
        "samples": [{"episode_index": 0, "frame_index": 4}],
        "config": {"action_names": ["joint"]},
    }))
    output = tmp_path / "report"
    lerobot_vla_analysis.analyze_actions(Namespace(
        predictions=predictions, summary=summary, dataset_root=tmp_path,
        output_dir=output, fps=30, stage_bins=1, horizons=[1, 2],
    ))
    for name in ("prompt_joint_horizon_mae.csv", "prompt_joint_stage_mae.csv"):
        table = pd.read_csv(output / name)
        assert table["mae"].tolist() == [2.0] * len(table)
        assert table["rmse"].tolist() == [2.0] * len(table)
