# Preserved macOS validation baseline

Original robot simulation revision: bdb1e11. The local compatibility changes and pre-existing parser comment are preserved at 93664fc. These results predate the later LIBERO upstream commits merged into the development branch.

Apple Silicon macOS 26.6.2, Python 3.13.7, MuJoCo 3.4.0, native CGL. 31 robot/task combinations × seeds 0–2 = 93 physics episodes, plus four robot RGB reach checks × three episodes = 12. All 105 episodes executed, with 47 task successes. Timeouts are task outcomes, not execution errors.

Existing simulation suite: 62 passed initially; the missing imageio and diffusers dependencies were subsequently installed and the remaining async environment test passed. The final retry log contains that test and six new backend-selection cases, all seven passing. The environment is an overlay over an existing Torch installation and is not the complete repository-pinned training environment. LIBERO/Plus end-to-end, policy training and video encoding were not validated here.

Raw outcomes, installed versions, initial and retry logs, a rendered RGB frame and the original benchmark driver are retained alongside this file. No aggregate learning-performance claim is made.
