from collections import deque
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as torchFunctional


class ReplayBuffer:
    """Store transitions for random replay sampling during DQN training."""

    def __init__(self, capacity, seed=0):
        self.capacity = int(capacity)
        self.buffer = deque(maxlen=self.capacity)
        self.randomGenerator = random.Random(seed)

    def __len__(self):
        return len(self.buffer)

    def push(self, state, action, reward, nextState, done, nextValidMask):
        self.buffer.append(
            (
                np.asarray(state, dtype=np.float32),
                int(action),
                float(reward),
                np.asarray(nextState, dtype=np.float32),
                bool(done),
                np.asarray(nextValidMask, dtype=bool),
            )
        )

    def sample(self, batchSize):
        batch = self.randomGenerator.sample(self.buffer, batchSize)
        states, actions, rewards, nextStates, dones, nextValidMasks = zip(*batch)
        return (
            np.stack(states),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.stack(nextStates),
            np.asarray(dones, dtype=np.float32),
            np.stack(nextValidMasks),
        )


class QNetwork(nn.Module):
    """Map the state, including preference weights, to one Q-value per action."""

    def __init__(self, nState, nActions, hiddenSize=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(nState, hiddenSize),
            nn.ReLU(),
            nn.Linear(hiddenSize, hiddenSize),
            nn.ReLU(),
            nn.Linear(hiddenSize, nActions),
        )

    def forward(self, stateTensor):
        return self.network(stateTensor)


class DqnAgent:
    """Custom PyTorch DQN with valid-action masking and target network."""

    def __init__(self, agentConfig, nState, nActions, device="cpu", seed=0):
        self.agentConfig = dict(agentConfig)
        self.nState = int(nState)
        self.nActions = int(nActions)
        self.device = torch.device(device)
        self.randomGenerator = np.random.default_rng(seed)

        hiddenSize = int(agentConfig.get("hiddenSize", 128))
        self.policyNetwork = QNetwork(nState, nActions, hiddenSize).to(self.device)
        self.targetNetwork = QNetwork(nState, nActions, hiddenSize).to(self.device)
        self.targetNetwork.load_state_dict(self.policyNetwork.state_dict())
        self.targetNetwork.eval()

        self.gamma = float(agentConfig.get("gamma", 0.97))
        self.batchSize = int(agentConfig.get("batchSize", 64))
        self.minReplaySize = int(agentConfig.get("minReplaySize", 256))
        self.optimizer = torch.optim.Adam(
            self.policyNetwork.parameters(), lr=float(agentConfig.get("learningRate", 0.001))
        )
        self.replayBuffer = ReplayBuffer(agentConfig.get("replayCapacity", 10000), seed=seed)
        self.lossName = str(agentConfig.get("loss", "huber")).lower()

    def getEpsilon(self, globalStep):
        epsilonStart = float(self.agentConfig.get("epsilonStart", 1.0))
        epsilonEnd = float(self.agentConfig.get("epsilonEnd", 0.05))
        decaySteps = max(1, int(self.agentConfig.get("epsilonDecaySteps", 6000)))
        progress = min(1.0, globalStep / decaySteps)
        return epsilonStart + progress * (epsilonEnd - epsilonStart)

    def selectAction(self, state, validMask, epsilon=0.0, env=None):
        """Epsilon-greedy action selection over valid actions only."""
        validActions = np.flatnonzero(np.asarray(validMask, dtype=bool))
        if len(validActions) == 0:
            raise ValueError("No valid actions available.")

        if self.randomGenerator.random() < epsilon:
            return int(self.randomGenerator.choice(validActions))

        self.policyNetwork.eval()
        with torch.no_grad():
            stateTensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            qValues = self.policyNetwork(stateTensor).squeeze(0).cpu().numpy()

        maskedQValues = np.full_like(qValues, -1e9, dtype=np.float32)
        maskedQValues[validActions] = qValues[validActions]
        return int(np.argmax(maskedQValues))

    def remember(self, state, action, reward, nextState, done, nextValidMask):
        self.replayBuffer.push(state, action, reward, nextState, done, nextValidMask)

    def learn(self):
        if len(self.replayBuffer) < self.minReplaySize:
            return None

        self.policyNetwork.train()
        states, actions, rewards, nextStates, dones, nextValidMasks = self.replayBuffer.sample(self.batchSize)
        statesTensor = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actionsTensor = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewardsTensor = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        nextStatesTensor = torch.as_tensor(nextStates, dtype=torch.float32, device=self.device)
        donesTensor = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        nextValidMasksTensor = torch.as_tensor(nextValidMasks, dtype=torch.bool, device=self.device)

        qValues = self.policyNetwork(statesTensor).gather(1, actionsTensor).squeeze(1)

        # Invalid meal-slot actions must not contribute to the bootstrap target.
        with torch.no_grad():
            nextQValues = self.targetNetwork(nextStatesTensor)
            nextQValues = nextQValues.masked_fill(~nextValidMasksTensor, -1e9)
            maxNextQValues = nextQValues.max(dim=1).values
            targetQValues = rewardsTensor + self.gamma * (1.0 - donesTensor) * maxNextQValues

        if self.lossName == "mse":
            loss = torchFunctional.mse_loss(qValues, targetQValues)
        else:
            loss = torchFunctional.smooth_l1_loss(qValues, targetQValues)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policyNetwork.parameters(), max_norm=10.0)
        self.optimizer.step()
        return float(loss.item())

    def updateTargetNetwork(self):
        self.targetNetwork.load_state_dict(self.policyNetwork.state_dict())

    def saveCheckpoint(self, checkpointPath, metadata=None):
        checkpointPath = Path(checkpointPath)
        checkpointPath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policyState": self.policyNetwork.state_dict(),
                "targetState": self.targetNetwork.state_dict(),
                "agentConfig": self.agentConfig,
                "nState": self.nState,
                "nActions": self.nActions,
                "metadata": metadata or {},
            },
            checkpointPath,
        )

    @classmethod
    def loadCheckpoint(cls, checkpointPath, device="cpu"):
        checkpoint = torch.load(checkpointPath, map_location=device)
        agent = cls(
            checkpoint["agentConfig"],
            checkpoint["nState"],
            checkpoint["nActions"],
            device=device,
            seed=int(checkpoint.get("metadata", {}).get("seed", 0)),
        )
        agent.policyNetwork.load_state_dict(checkpoint["policyState"])
        agent.targetNetwork.load_state_dict(checkpoint["targetState"])
        agent.policyNetwork.eval()
        agent.targetNetwork.eval()
        return agent, checkpoint.get("metadata", {})
