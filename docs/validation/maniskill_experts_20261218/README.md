# Local expert integration validation, 2026-12-18

Implementation commit: e6f94988295f2e5385c9bc4318ca6301ba77dc42.
The new source behavior matches that tested in the logs; final prose was added
before committing. The MuJoCo CLI explicitly ran on the clean commit above.

- Mac regression:102 passed,19 skipped. Skips are six HAB physical cases and
  thirteen official ManiSkill expert cases. No HAB work was added.
- Mac transport:all twelve task environments passed actual SAPIEN/PhysX rollout
  transport and fingerprint checks using an explicitly marked planner double.
  These are NOT successful official-expert task demonstrations.
- Local Linux/amd64 container:85 contracts passed,36 physical cases skipped.
- All twelve actual upstream solver functions imported and matched signatures;
  metadata records the shared upstream Python source hash and MPlib0.1.1.
- Native Mac MuJoCo auto selection:SO101 Reach expert3/3,36 transitions,
  100BC updates,learned evaluation0/3. Completed-stage --resume preserved all
  file hashes/mtimes and attempt counts. The small BC is not a qualified policy.
- Official ManiSkill expert success is NOT validated:the local Docker container
  exposed Mesa llvmpipe to vulkaninfo,but SAPIEN rejected scene/material device
  creation. The retained blocker log failed before the official expert ran.
  The final dependency image does not force that software Vulkan ICD.
- User chose to complete local integration and defer Ubuntu validation.
  No remote SSH connections were performed.

The MPlib0.2.1 initial install conflicted with the pinned nightly's Linux
requirement0.1.1;the final runtime follows0.1.1 and pip check passed. This version
has no exposed global planner seed API;concrete planned actions are stored and
verified,but regenerated stochastic OMPL paths are not promised identical.

Original absolute artifact paths in copied manifests refer to the temporary
runs. These are evidence copies,not relocatable resumed experiments. This
archive advances HEAD;strict source/package/config checks intentionally reject
resuming runs after source provenance changes. Start a new run at the current
revision. See docs/maniskill_experts.md for scope and prepared Ubuntu commands.
