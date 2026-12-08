from pathlib import Path, PureWindowsPath
import pandas as pd
import numpy as np

from src.agents.baselines import GreedyImmediatePolicy, RandomValidPolicy
from src.agents.dqnAgent import DqnAgent
from src.envs.mealPlanningEnv import (
    MealPlanningEnv,
    makeAbruptWeightSchedule,
    makeFixedWeightSchedule,
    makeGradualWeightSchedule,
    makeShockWeightSchedule,
)
from src.metrics.metrics import addRollingRewards, summariseStepLogs
from src.utils.config import getEpisodeStepCount
from src.utils.logging import readCsvIfExists, writeRowsCsv
from src.utils.logRows import makeStepLogRow


def stableTextSeed(textValue):
    """Convert text to a small deterministic seed without using Python's randomised hash."""
    return sum((index + 1) * ord(character) for index, character in enumerate(str(textValue)))


def resolveCheckpointPath(projectRoot, checkpointPath):
    """Resolve manifest checkpoint paths written with Windows or POSIX separators."""
    checkpointText = str(checkpointPath).strip()
    candidatePath = Path(checkpointText)
    if candidatePath.is_absolute():
        return candidatePath
    if "\\" in checkpointText:
        candidatePath = Path(*PureWindowsPath(checkpointText).parts)
    return Path(projectRoot) / candidatePath


def makeScenarioId(scenarioType, sourceRegime, targetRegime):
    if scenarioType == "fixed":
        return f"fixed_{sourceRegime}"
    return f"{scenarioType}_{sourceRegime}_to_{targetRegime}"


def makeEvalEnvSeed(evalSeed, scenarioId, evalEpisodeId):
    """Use the same environment seed for every policy in a matched evaluation episode."""
    return int(evalSeed) * 1_000_000 + stableTextSeed(scenarioId) * 100 + int(evalEpisodeId)


def _weightsForRegime(config, regimeName):
    return np.asarray(config["preferenceRegimes"][regimeName], dtype=np.float32)


def getRecoveryThreshold(envConfig):
    """Support the documented snake_case key while reading older camelCase configs."""
    return float(envConfig.get("recovery_threshold", envConfig.get("recoveryThreshold", 0.90)))


def _buildOptionalShockScenarios(config, nSteps):
    """Build the optional shock scenarios when explicitly enabled."""
    evalConfig = config["evaluation"]
    if not bool(evalConfig.get("enableShockEvaluation", False)):
        return []

    scenarios = []
    balancedWeights = _weightsForRegime(config, "balanced")
    for targetRegime in evalConfig.get("shockTargets", []):
        targetWeights = _weightsForRegime(config, targetRegime)
        startStep = int(evalConfig.get("shockStartStep", 11))
        endStep = int(evalConfig.get("shockEndStep", 16))
        scenarioId = makeScenarioId("shock", "balanced", targetRegime)
        scenarios.append(
            {
                "scenarioId": scenarioId,
                "scenarioName": "shock",
                "scenarioType": "shock",
                "sourceRegime": "balanced",
                "regimeName": "balanced",
                "targetRegime": targetRegime,
                "shiftStep": startStep,
                "shiftEndStep": endStep,
                "schedule": makeShockWeightSchedule(balancedWeights, targetWeights, startStep, endStep, nSteps=nSteps),
            }
        )
    return scenarios


def buildEvaluationScenarios(config):
    """Build fixed, abrupt, and gradual preference schedules from config."""
    nSteps = getEpisodeStepCount(config)
    evalConfig = config["evaluation"]
    scenarios = []

    for regimeName in evalConfig.get("fixedRegimes", config["preferenceRegimes"].keys()):
        weights = _weightsForRegime(config, regimeName)
        scenarioId = makeScenarioId("fixed", regimeName, regimeName)
        scenarios.append(
            {
                "scenarioId": scenarioId,
                "scenarioName": "fixed",
                "scenarioType": "fixed",
                "sourceRegime": regimeName,
                "regimeName": regimeName,
                "targetRegime": regimeName,
                "shiftStep": -1,
                "shiftEndStep": -1,
                "schedule": makeFixedWeightSchedule(weights, nSteps=nSteps),
            }
        )

    balancedWeights = _weightsForRegime(config, "balanced")
    for targetRegime in evalConfig.get("abruptTargets", []):
        targetWeights = _weightsForRegime(config, targetRegime)
        shiftStep = int(evalConfig.get("abruptShiftStep", 11))
        scenarioId = makeScenarioId("abrupt", "balanced", targetRegime)
        scenarios.append(
            {
                "scenarioId": scenarioId,
                "scenarioName": "abrupt",
                "scenarioType": "abrupt",
                "sourceRegime": "balanced",
                "regimeName": "balanced",
                "targetRegime": targetRegime,
                "shiftStep": shiftStep,
                "shiftEndStep": -1,
                "schedule": makeAbruptWeightSchedule(balancedWeights, targetWeights, shiftStep, nSteps=nSteps),
            }
        )

    for targetRegime in evalConfig.get("gradualTargets", []):
        targetWeights = _weightsForRegime(config, targetRegime)
        startStep = int(evalConfig.get("gradualStartStep", 7))
        endStep = int(evalConfig.get("gradualEndStep", 14))
        scenarioId = makeScenarioId("gradual", "balanced", targetRegime)
        scenarios.append(
            {
                "scenarioId": scenarioId,
                "scenarioName": "gradual",
                "scenarioType": "gradual",
                "sourceRegime": "balanced",
                "regimeName": "balanced",
                "targetRegime": targetRegime,
                "shiftStep": startStep,
                "shiftEndStep": endStep,
                "schedule": makeGradualWeightSchedule(balancedWeights, targetWeights, startStep, endStep, nSteps=nSteps),
            }
        )

    scenarios.extend(_buildOptionalShockScenarios(config, nSteps))

    return scenarios


def _evaluatePolicy(config, runPaths, catalogueFrame, policy, policyInfo, scenario, evalSeed):
    evalRows = []
    episodeCount = int(config["evaluation"].get("episodes", 20))
    for episodeIndex in range(episodeCount):
        # Matching this seed across policies keeps the environment initialisation fair.
        envSeed = makeEvalEnvSeed(evalSeed, scenario["scenarioId"], episodeIndex)
        env = MealPlanningEnv(config["environment"], catalogueFrame, scenario["schedule"], seed=envSeed)
        state = env.reset()
        done = False

        while not done:
            validMask = env.getValidActionMask()
            action = policy.selectAction(state, validMask, epsilon=0.0, env=env)
            nextState, _, done, info = env.step(action)
            evalRows.append(
                makeStepLogRow(
                    runPaths["runId"],
                    "eval",
                    policyInfo["modelName"],
                    policyInfo["modelType"],
                    evalSeed,
                    episodeIndex,
                    scenario["scenarioName"],
                    scenario["regimeName"],
                    scenario["targetRegime"],
                    scenario["shiftStep"],
                    info,
                    shiftEndStep=scenario.get("shiftEndStep", -1),
                    scenarioId=scenario["scenarioId"],
                    scenarioType=scenario["scenarioType"],
                    sourceRegime=scenario["sourceRegime"],
                    evalEpisodeId=episodeIndex,
                    evalEnvSeed=envSeed,
                )
            )
            state = nextState
    return evalRows


def _loadDqnPolicies(config, runPaths):
    manifestPath = runPaths["checkpointsDir"] / "model_manifest.csv"
    manifestFrame = readCsvIfExists(manifestPath)
    policies = []
    for _, row in manifestFrame.iterrows():
        checkpointPath = resolveCheckpointPath(runPaths["projectRoot"], row["checkpointPath"])
        agent, _ = DqnAgent.loadCheckpoint(checkpointPath, device=config.get("device", "cpu"))
        policies.append(
            (
                agent,
                {
                    "modelName": str(row["modelName"]),
                    "modelType": str(row["modelType"]),
                    "seed": int(row["seed"]),
                    "regimeName": str(row["regimeName"]),
                },
            )
        )
    return policies


def _makeBaselinePolicies(config):
    policies = []
    for seed in config.get("seeds", [101]):
        policies.append(
            (
                RandomValidPolicy(seed=int(seed)),
                {
                    "modelName": "random_valid",
                    "modelType": "baseline",
                    "seed": int(seed),
                    "regimeName": "none",
                },
            )
        )
        policies.append(
            (
                GreedyImmediatePolicy(),
                {
                    "modelName": "greedy_immediate",
                    "modelType": "baseline",
                    "seed": int(seed),
                    "regimeName": "none",
                },
            )
        )
    return policies


def evaluateModels(config, runPaths, catalogueFrame, includeDqn=True):
    """Evaluate trained DQNs and baselines under fixed and shifting preferences."""
    scenarios = buildEvaluationScenarios(config)
    policies = []
    if includeDqn:
        policies.extend(_loadDqnPolicies(config, runPaths))
    if config["evaluation"].get("includeBaselines", True):
        policies.extend(_makeBaselinePolicies(config))

    allStepRows = []
    for policy, policyInfo in policies:
        evalSeed = int(policyInfo["seed"])
        for scenario in scenarios:
            allStepRows.extend(_evaluatePolicy(config, runPaths, catalogueFrame, policy, policyInfo, scenario, evalSeed))

    stepFrame = addRollingRewards(pd.DataFrame(allStepRows))
    writeRowsCsv(runPaths["logsDir"] / "eval_step_logs.csv", stepFrame.to_dict("records"))

    episodeFrame = summariseStepLogs(
        stepFrame,
        recoveryWindow=int(config["environment"].get("recoveryWindow", 3)),
        recoveryThreshold=getRecoveryThreshold(config["environment"]),
    )
    writeRowsCsv(runPaths["logsDir"] / "eval_episode_logs.csv", episodeFrame.to_dict("records"))
    return stepFrame, episodeFrame
