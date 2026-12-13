# Simulation status

[MuJoCo validation](mujoco_validation.md) covers four robot configurations, recording, replay, one offline ACP update and HIL-SERL resume. Real recording checks cover dual SO-101 only. [Contact task reliability varies](mujoco_expert_verification.md).

4090rog full state-expert run at 19ad470: [original](libero_results.csv) 3891/4000 (50 official and 50 randomized resets per task), Plus 10004/10030 (one start per variant). Horizons differ. These scores do not measure visual policy robustness.

| Plus category | Successes / trials |
|---|---:|
| Background Textures | 1076 / 1076 |
| Camera Viewpoints | 1599 / 1599 |
| Language Instructions | 1537 / 1537 |
| Light Conditions | 1142 / 1142 |
| Objects Layout | 1499 / 1525 |
| Robot Initial States | 1550 / 1550 |
| Sensor Noise | 1601 / 1601 |

[Planning changes in c052dc9](libero_expert.md#shared-planning-regression-check-against-19ad470): plate 79 → 95, paired basket 87 → 100, microwave 84 → 95 out of 100 each during development. Plus subset 21/21 and RGB checks 3/3. Microwave randomized starts differed. Final wrist adjustment spot checked only. Full rerun pending.
