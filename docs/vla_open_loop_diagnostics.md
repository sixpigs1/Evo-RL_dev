# Open-loop action and value diagnostics

Run the evaluator on a local LeRobot dataset with a chunk-producing policy. Repeat
`--checkpoint` to compare checkpoints on the same samples and seed. Supply
`--vlm-model-name` when an Evo-1 checkpoint needs a local backbone override.
Use matching action semantics, joint order, observation features and units across checkpoints.

```bash
python examples/open_loop_trainset_eval.py --dataset-root /path/to/dataset \
  --checkpoint /path/to/pretrained_model --output-dir outputs/open_loop/run
lerobot-vla-analysis action --dataset-root /path/to/dataset \
  --predictions outputs/open_loop/run/predictions.npz \
  --summary outputs/open_loop/run/summary.json --output-dir outputs/open_loop/report
```

The action report measures cumulative horizon and episode-progress MAE/RMSE for
each joint. Reference windows are masked past the end of an episode. Compare a
held-out dataset when evaluating generalization. Closed-loop robot tests measure
the effects of prediction errors on future observations and task completion.

`lerobot-vla-analysis value --help` lists the configurable value, target, and
advantage columns for comparing value predictions on train and held-out datasets.
