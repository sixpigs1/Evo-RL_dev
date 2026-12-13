"""Copy one of these contracts into your own importable module.

Set algorithm.factory to 'your_module:YourAlgorithm'. Implement the mathematical
update in your plugin, keeping the shared collection, batching and resume loops.
These templates intentionally raise rather than pretend to implement an algorithm.
"""

from lerobot.experiments import Algorithm, AlgorithmMode


class OfflineAlgorithm(Algorithm):
    mode = AlgorithmMode.OFFLINE

    def update(self, batch):
        # batch['observations'] and batch['actions']; additional columns when recorded.
        raise NotImplementedError("Implement your offline loss and optimizer step")


class OffPolicyAlgorithm(Algorithm):
    mode = AlgorithmMode.OFF_POLICY

    def update(self, batch):
        # Random replay batches; terminated and truncated are independent arrays.
        raise NotImplementedError("Implement your replay-based update")


class OnPolicyAlgorithm(Algorithm):
    mode = AlgorithmMode.ON_POLICY

    def update(self, batch):
        # Contiguous rollout, consumed once. act() extras carry log_prob/value.
        # PPO-style multiple epochs/minibatches belong INSIDE this update method.
        raise NotImplementedError("Implement your rollout-based update")


# Each template also requires act(), state_dict(), and load_state_dict() from the
# Algorithm contract. Include optimizer, scheduler, private RNG and recurrent state.
# See the runnable LinearBC plugin for a complete minimal implementation.
