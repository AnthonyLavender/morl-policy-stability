import numpy as np


class RandomValidPolicy:
    """Random baseline constrained by the valid-action mask."""

    def __init__(self, seed=0):
        self.randomGenerator = np.random.default_rng(seed)

    def selectAction(self, state, validMask, epsilon=0.0, env=None):
        validActions = np.flatnonzero(np.asarray(validMask, dtype=bool))
        if len(validActions) == 0:
            raise ValueError("No valid actions available.")
        return int(self.randomGenerator.choice(validActions))


class GreedyImmediatePolicy:
    """Greedy baseline that maximises immediate scalar reward at each step."""

    def selectAction(self, state, validMask, epsilon=0.0, env=None):
        if env is None:
            raise ValueError("GreedyImmediatePolicy requires env.previewReward().")

        validActions = np.flatnonzero(np.asarray(validMask, dtype=bool))
        if len(validActions) == 0:
            raise ValueError("No valid actions available.")

        bestAction = int(validActions[0])
        bestReward = -float("inf")
        for action in validActions:
            scalarReward, _ = env.previewReward(int(action))
            if scalarReward > bestReward:
                bestReward = scalarReward
                bestAction = int(action)
        return bestAction
