import numpy as np

from src.agents.dqnAgent import DqnAgent
from src.envs.mealPlanningEnv import (
    MealPlanningEnv,
    makeAbruptWeightSchedule,
    makeFixedWeightSchedule,
    makeGradualWeightSchedule,
)
from src.utils.config import getEpisodeStepCount
from src.utils.logging import appendRowsCsv, writeRowsCsv
from src.utils.logRows import makeStepLogRow
from src.utils.seeding import setGlobalSeeds


def _stableTextSeed(textValue):
    return sum((index + 1) * ord(character) for index, character in enumerate(textValue))


def _weightsForRegime(config, regimeName):
    return np.asarray(config["preferenceRegimes"][regimeName], dtype=np.float32)


def _makeTrainingSchedule(config, fixedRegimeName, pcRegimes, randomGenerator, episodeStepCount):
    """Build the preference schedule for one training episode."""
    trainingConfig = config["training"]
    if fixedRegimeName is not None:
        weights = _weightsForRegime(config, fixedRegimeName)
        return {
            "scenarioName": "training_fixed",
            "regimeName": fixedRegimeName,
            "targetRegime": "none",
            "shiftStep": -1,
            "shiftEndStep": -1,
            "schedule": makeFixedWeightSchedule(weights, nSteps=episodeStepCount),
        }

    # The locked final run uses only fixed-weight episodes during training.
    # Mixed abrupt/gradual schedules are retained as an optional development path.
    if not bool(trainingConfig.get("mixed_shift_training", False)):
        regimeName = str(randomGenerator.choice(pcRegimes))
        weights = _weightsForRegime(config, regimeName)
        return {
            "scenarioName": "training_fixed",
            "regimeName": regimeName,
            "targetRegime": "none",
            "shiftStep": -1,
            "shiftEndStep": -1,
            "schedule": makeFixedWeightSchedule(weights, nSteps=episodeStepCount),
        }

    probabilities = trainingConfig.get("mixedScheduleProbabilities", {})
    scheduleTypes = ["fixed", "abrupt", "gradual"]
    scheduleProbabilities = np.asarray(
        [probabilities.get("fixed", 0.70), probabilities.get("abrupt", 0.15), probabilities.get("gradual", 0.15)],
        dtype=float,
    )
    scheduleProbabilities = scheduleProbabilities / scheduleProbabilities.sum()
    scheduleType = str(randomGenerator.choice(scheduleTypes, p=scheduleProbabilities))

    if scheduleType == "fixed":
        regimeName = str(randomGenerator.choice(pcRegimes))
        weights = _weightsForRegime(config, regimeName)
        return {
            "scenarioName": "training_fixed",
            "regimeName": regimeName,
            "targetRegime": "none",
            "shiftStep": -1,
            "shiftEndStep": -1,
            "schedule": makeFixedWeightSchedule(weights, nSteps=episodeStepCount),
        }

    evalConfig = config["evaluation"]
    balancedWeights = _weightsForRegime(config, "balanced")
    targetRegime = str(randomGenerator.choice(trainingConfig.get("shiftTrainingTargets", ["strong_nutrition"])))
    targetWeights = _weightsForRegime(config, targetRegime)
    if scheduleType == "abrupt":
        shiftStep = int(evalConfig.get("abruptShiftStep", 11))
        return {
            "scenarioName": "training_abrupt",
            "regimeName": "balanced",
            "targetRegime": targetRegime,
            "shiftStep": shiftStep,
            "shiftEndStep": -1,
            "schedule": makeAbruptWeightSchedule(balancedWeights, targetWeights, shiftStep, nSteps=episodeStepCount),
        }

    startStep = int(evalConfig.get("gradualStartStep", 7))
    endStep = int(evalConfig.get("gradualEndStep", 14))
    return {
        "scenarioName": "training_gradual",
        "regimeName": "balanced",
        "targetRegime": targetRegime,
        "shiftStep": startStep,
        "shiftEndStep": endStep,
        "schedule": makeGradualWeightSchedule(balancedWeights, targetWeights, startStep, endStep, nSteps=episodeStepCount),
    }


def _makeTrainingEpisodeRow(runId, modelName, modelType, seed, episodeIndex, scheduleInfo, stepRows):
    finiteLossValues = [row["loss"] for row in stepRows if not np.isnan(row["loss"])]
    return {
        "runId": runId,
        "phase": "train",
        "modelName": modelName,
        "modelType": modelType,
        "seed": seed,
        "episode": episodeIndex,
        "scenarioName": scheduleInfo["scenarioName"],
        "regimeName": scheduleInfo["regimeName"],
        "targetRegime": scheduleInfo["targetRegime"],
        "shiftStep": scheduleInfo["shiftStep"],
        "shiftEndStep": scheduleInfo["shiftEndStep"],
        "steps": len(stepRows),
        "totalScalarReward": float(sum(row["scalarReward"] for row in stepRows)),
        "avgScalarReward": float(np.mean([row["scalarReward"] for row in stepRows])),
        "totalCostReward": float(sum(row["rCost"] for row in stepRows)),
        "totalNutritionReward": float(sum(row["rNutrition"] for row in stepRows)),
        "totalWasteReward": float(sum(row["rWaste"] for row in stepRows)),
        "avgCostReward": float(np.mean([row["rCost"] for row in stepRows])),
        "avgNutritionReward": float(np.mean([row["rNutrition"] for row in stepRows])),
        "avgWasteReward": float(np.mean([row["rWaste"] for row in stepRows])),
        "finalEpsilon": float(stepRows[-1]["epsilon"]),
        "meanLoss": float(np.mean(finiteLossValues)) if finiteLossValues else np.nan,
    }


def trainOneDqn(config, runPaths, catalogueFrame, seed, modelName, modelType, fixedRegimeName=None):
    """Train either a preference-conditioned DQN or one fixed-regime specialist."""
    trainingConfig = config["training"]
    setGlobalSeeds(seed + _stableTextSeed(modelName))

    agent = DqnAgent(
        trainingConfig,
        nState=12,
        nActions=len(catalogueFrame),
        device=config.get("device", "cpu"),
        seed=seed + _stableTextSeed(modelName),
    )

    episodeCount = int(trainingConfig.get("episodes", 2000))
    targetUpdateEvery = int(trainingConfig.get("targetUpdateEvery", 100))
    trainEvery = int(trainingConfig.get("trainEvery", 1))
    checkpointEvery = int(trainingConfig.get("checkpointEvery", 500))
    logTrainingSteps = bool(trainingConfig.get("logTrainingSteps", True))
    pcRegimes = list(trainingConfig.get("pcRegimes", config["preferenceRegimes"].keys()))
    randomGenerator = np.random.default_rng(seed + _stableTextSeed(modelName) + 17)
    episodeStepCount = getEpisodeStepCount(config)

    stepLogPath = runPaths["logsDir"] / "train_step_logs.csv"
    episodeLogPath = runPaths["logsDir"] / "train_episode_logs.csv"
    globalStep = 0

    for episodeIndex in range(episodeCount):
        scheduleInfo = _makeTrainingSchedule(config, fixedRegimeName, pcRegimes, randomGenerator, episodeStepCount)
        env = MealPlanningEnv(
            config["environment"],
            catalogueFrame,
            scheduleInfo["schedule"],
            seed=seed * 100000 + episodeIndex + _stableTextSeed(modelName),
        )
        state = env.reset()
        done = False
        episodeStepRows = []

        while not done:
            validMask = env.getValidActionMask()
            epsilon = agent.getEpsilon(globalStep)
            action = agent.selectAction(state, validMask, epsilon=epsilon)
            nextState, reward, done, info = env.step(action)
            nextValidMask = env.getValidActionMask()
            agent.remember(state, action, reward, nextState, done, nextValidMask)

            lossValue = agent.learn() if globalStep % trainEvery == 0 else None
            # Periodically copy the policy network into the fixed target network.
            if globalStep > 0 and globalStep % targetUpdateEvery == 0:
                agent.updateTargetNetwork()

            stepRow = makeStepLogRow(
                runPaths["runId"],
                "train",
                modelName,
                modelType,
                seed,
                episodeIndex,
                scheduleInfo["scenarioName"],
                scheduleInfo["regimeName"],
                scheduleInfo["targetRegime"],
                scheduleInfo["shiftStep"],
                info,
                shiftEndStep=scheduleInfo["shiftEndStep"],
                epsilon=epsilon,
                lossValue=lossValue,
            )
            episodeStepRows.append(stepRow)
            state = nextState
            globalStep += 1

        if logTrainingSteps:
            appendRowsCsv(stepLogPath, episodeStepRows)
        appendRowsCsv(
            episodeLogPath,
            [
                _makeTrainingEpisodeRow(
                    runPaths["runId"],
                    modelName,
                    modelType,
                    seed,
                    episodeIndex,
                    scheduleInfo,
                    episodeStepRows,
                )
            ],
        )

        if checkpointEvery > 0 and (episodeIndex + 1) % checkpointEvery == 0:
            checkpointPath = runPaths["checkpointsDir"] / f"{modelName}_seed{seed}_episode{episodeIndex + 1}.pt"
            agent.saveCheckpoint(
                checkpointPath,
                metadata={
                    "seed": seed,
                    "modelName": modelName,
                    "modelType": modelType,
                    "regimeName": fixedRegimeName or scheduleInfo["regimeName"],
                    "episode": episodeIndex + 1,
                },
            )

    finalCheckpointPath = runPaths["checkpointsDir"] / f"{modelName}_seed{seed}.pt"
    agent.saveCheckpoint(
        finalCheckpointPath,
        metadata={
            "seed": seed,
            "modelName": modelName,
            "modelType": modelType,
            "regimeName": fixedRegimeName or "sampled",
            "episode": episodeCount,
        },
    )
    return {
        "modelName": modelName,
        "modelType": modelType,
        "seed": seed,
        "regimeName": fixedRegimeName or "sampled",
        "checkpointPath": finalCheckpointPath.relative_to(runPaths["projectRoot"]).as_posix(),
    }


def trainModels(config, runPaths, catalogueFrame):
    """Train all requested DQN models and write a checkpoint manifest."""
    manifestRows = []
    for seed in config.get("seeds", [101]):
        if config["training"].get("trainPreferenceConditioned", True):
            manifestRows.append(
                trainOneDqn(
                    config,
                    runPaths,
                    catalogueFrame,
                    seed=int(seed),
                    modelName="pc_dqn",
                    modelType="preference_conditioned",
                    fixedRegimeName=None,
                )
            )

        if config["training"].get("trainFixed", True):
            for regimeName in config["training"].get("fixedRegimes", ["balanced"]):
                manifestRows.append(
                    trainOneDqn(
                        config,
                        runPaths,
                        catalogueFrame,
                        seed=int(seed),
                        modelName=f"fixed_{regimeName}",
                        modelType="fixed_weight",
                        fixedRegimeName=regimeName,
                    )
                )

    writeRowsCsv(runPaths["checkpointsDir"] / "model_manifest.csv", manifestRows)
    return manifestRows
