# Research algorithm extensions

`lerobot.experiments` provides an additional extension path for simulation
research. Existing LeRobot policies, SAC actor/learner and ACP commands keep
their existing APIs. They can also be invoked as command stages by the experiment
runner described in `experiments.md`.

## Contract

An algorithm factory is an importable `module:factory` taking an
`AlgorithmContext` and returning `Algorithm`. There is no central list to edit.
The context contains a seed, parameters, environment specification, a NumPy
generator, and optionally the environment. Use the environment specification to
validate your model dimensions and action semantics.

Implement:

- `act(observation, deterministic=...) -> PolicyAction(action, extras)`;
- `update(batch) -> {metric: finite_number}`;
- `state_dict()` and `load_state_dict(state)`;
- `reset()` when episode-local action queues or recurrent state are used.

The plugin owns input preprocessing, action postprocessing, losses, optimizers,
schedulers and model-specific device handling. Its checkpoint must preserve all
of those states, private random generators and recurrent state where applicable.
`act` must not optimize weights. Evaluation passes `deterministic=True`.

An `Observation` is a mapping of feature names to NumPy arrays. The MuJoCo adapter
uses `observation.state` for follower-order joint readings and
`observation.images.<camera>` for HWC uint8 images. It does not add privileged
object state to ordinary policy observations. State-only tasks can therefore be
partially observed; choose inputs appropriate to the research question.

`PolicyAction.action` is one finite 1D array. Action units follow the environment
specification: absolute follower targets, or normalized targets when named ranges
are supplied. `extras` carries information such as log probabilities and value
predictions required by on-policy learning. Do not save graph-attached tensors
across a rollout; detach/copy them or reconstruct differentiable quantities during
the update.

## Three training loops

| Mode | Data passed to update | Budget |
| --- | --- | --- |
| `offline` | Random batches from the selected local dataset | Optimizer updates |
| `off_policy` | Random replay batches; actual executed targets are recorded | Environment steps, with configured updates per step |
| `on_policy` | Consecutive rollout chunks, consumed once | Environment steps and rollout length |

All batches use `observations` (feature mapping), `actions` and, when recorded,
`next_observations`, `rewards`, `terminated`, `truncated`, and `extras` (one mapping
per transition). The online loops always provide the transition columns. Offline
demonstrations do not automatically contain rewards or next states. The dataset
adapter never invents missing rewards or joins observations across episodes.

Termination and truncation remain distinct. The next observation of a terminal
transition is captured before reset. Algorithms choose their own bootstrapping
semantics. On-policy algorithms receive a final shorter rollout at the total step
limit. PPO-style repeated minibatch epochs belong inside their `update` method.

On-policy collection rejects environment-modified actions because cached
likelihoods would describe a different action. If your action distribution needs
clipping or transformations, implement the matching distribution/log probability
and environment adapter. Off-policy warmup requires finite action bounds.

## Dataset and environment adapters

Local NPZ datasets use `observation.*` columns and `action`. Optional transition
columns are `next.observation.*`, `reward`, `terminated`, `truncated`, and
`episode_index`. Archives load without pickle. The local LeRobot adapter exposes
recorded observation/action columns and recorded reward/done columns when present;
algorithms requiring additional next-state fields should supply a dataset adapter
with explicit transition alignment rather than infer adjacency blindly.

The LeRobot adapter converts standard CHW float images to HWC uint8 so a plugin
can apply the same preprocessing during dataset training and environment inference.
Custom dataset factories can be selected in the workflow without editing this adapter.

The environment factory takes a parameters dictionary and returns an object with
`spec`, `reset`, `step`, `sample_action`, `state_dict`, `load_state_dict`, `close`.
Exact online resume requires snapshot restoration, including task progress and
environment randomness. The supplied MuJoCo adapter uses the existing simulator
snapshot format and checks its scene/asset versions.

## Examples and boundaries

`lerobot.experiments.algorithms:LinearBC` is a complete, executable NumPy behavior
cloning reference. It demonstrates loss calculation, updates, inference and state
restoration; it is not a production VLA/ACP baseline. `ScriptedExpert` is a
privileged, nonlearning reference for collection/evaluation.

`examples/experiments/custom_algorithm.py` provides the three extension templates.
They deliberately require an implementation of the algorithm mathematics and
checkpoint methods before they can be instantiated. Adding a new algorithm means
creating its module and selecting its factory in configuration. These contracts
do not claim that PPO/TD3/IQL or other baseline implementations have been added.
