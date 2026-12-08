from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from src.experiments.aggregate import _makeReportTables, _seedLevelSummary, _writeMarkdown
from src.experiments.evaluate import buildEvaluationScenarios, makeEvalEnvSeed, resolveCheckpointPath
from src.metrics.metrics import (
    makeGradualTransitionProfile,
    makePostTargetSpecialistGapFrame,
    addTargetRescoredReward,
    makeRecoverySensitivity,
    makeShiftDriftFrame,
    makeShiftTrajectoryProfile,
    summariseAcrossSeeds,
    summariseStepLogs,
)
from src.metrics.pareto import addPairedEmpiricalNonDominanceColumns, nonDominatedMask
from src.plotting.plots import (
    plotFilteredShifts,
    plotReportAbruptTargetRescored,
    plotReportFixedObjectiveResponse,
    plotReportGradualTargetResponse,
    plotReportGradualTransitionProfile,
    plotReportMultidimensionalShiftProfile,
    plotReportPairedNonDominance,
    plotReportPairedNonDominanceHeatmap,
    plotReportShiftComparison,
)
from src.utils.artifacts import validateRunArtifacts
from src.utils.config import loadConfig, loadYaml
from src.utils.integrity import writeIntegrityManifest
from src.utils.reporting import labelModel


FINAL_RUN_ID = "final_v2-20260706-174833"


def _stepRow(
    modelName="pc_dqn",
    modelType="preference_conditioned",
    seed=1,
    episode=0,
    scenarioId="abrupt_balanced_to_strong_cost",
    scenarioName="abrupt",
    targetRegime="strong_cost",
    step=0,
    action=0,
    slot="breakfast",
    category="quick",
    vectorReward=None,
    weights=None,
    shiftStep=3,
    shiftEndStep=-1,
    evalEnvSeed=101,
):
    vectorReward = vectorReward or [0.5, 0.4, 0.3]
    weights = weights or ([0.34, 0.33, 0.33] if step < shiftStep else [0.8, 0.1, 0.1])
    return {
        "runId": "test",
        "phase": "eval",
        "modelName": modelName,
        "modelType": modelType,
        "seed": seed,
        "episode": episode,
        "evalEpisodeId": episode,
        "evalEnvSeed": evalEnvSeed,
        "scenarioId": scenarioId,
        "scenarioName": scenarioName,
        "scenarioType": scenarioName,
        "sourceRegime": "balanced",
        "regimeName": "balanced" if scenarioName != "fixed" else targetRegime,
        "targetRegime": targetRegime,
        "shiftStep": shiftStep,
        "shiftEndStep": shiftEndStep,
        "step": step,
        "day": step // 3,
        "slot": slot,
        "mealType": slot,
        "category": category,
        "selectedAction": action,
        "mealId": action,
        "wCost": weights[0],
        "wNutrition": weights[1],
        "wWaste": weights[2],
        "scalarReward": float(np.dot(vectorReward, weights)),
        "rCost": vectorReward[0],
        "rNutrition": vectorReward[1],
        "rWaste": vectorReward[2],
        "isValidAction": True,
        "validActionCount": 3,
    }


def testParetoNonDominatedMask():
    points = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [0.8, 1.2, 1.0],
            [0.5, 0.5, 0.5],
        ]
    )
    mask = nonDominatedMask(points)
    assert mask.tolist() == [True, True, False]


def testPairedEmpiricalNonDominanceUsesMatchedEnvironmentInitialisation():
    frame = pd.DataFrame(
        [
            {"modelName": "a", "scenarioId": "s", "seed": 1, "evalEpisodeId": 0, "evalEnvSeed": 10, "totalCostReward": 1, "totalNutritionReward": 1, "totalWasteReward": 1},
            {"modelName": "b", "scenarioId": "s", "seed": 1, "evalEpisodeId": 0, "evalEnvSeed": 10, "totalCostReward": 2, "totalNutritionReward": 2, "totalWasteReward": 2},
            {"modelName": "c", "scenarioId": "s", "seed": 1, "evalEpisodeId": 0, "evalEnvSeed": 11, "totalCostReward": 0, "totalNutritionReward": 0, "totalWasteReward": 0},
        ]
    )
    resultFrame = addPairedEmpiricalNonDominanceColumns(frame)

    assert bool(resultFrame[resultFrame["modelName"] == "a"].iloc[0]["isPairedEmpiricalNonDominated"]) is False
    assert bool(resultFrame[resultFrame["modelName"] == "b"].iloc[0]["isPairedEmpiricalNonDominated"]) is True
    assert bool(resultFrame[resultFrame["modelName"] == "c"].iloc[0]["isPairedEmpiricalNonDominated"]) is True


def testReportLabelHelperUsesShortLabels():
    assert labelModel("pc_dqn") == "PC-DQN"
    assert labelModel("fixed_strong_cost") == "Fixed (Strong Cost)"


def testStepLogSummaryUsesCorrectedRecoveryMetricNames():
    rows = []
    for step in range(6):
        rows.append(
            _stepRow(
                step=step,
                action=step % 2,
                category="quick" if step < 3 else "fresh",
                vectorReward=[0.8, 0.1, 0.1] if step < 3 else [0.4 + 0.05 * step, 0.1, 0.1],
            )
        )
    summaryFrame = summariseStepLogs(pd.DataFrame(rows), recoveryWindow=2, recoveryThreshold=0.9)

    assert len(summaryFrame) == 1
    assert "policyDriftL1" not in summaryFrame.columns
    assert "targetWeightedRewardDrop" not in summaryFrame.columns
    assert "targetWeightedImmediateChange" in summaryFrame.columns
    assert "initialDeficitPresent" in summaryFrame.columns
    assert "recoveryRequired" in summaryFrame.columns
    assert "initialPerformanceDeficit" in summaryFrame.columns
    assert summaryFrame.iloc[0]["validActionRate"] == 1.0


def testTargetWeightedImmediateChangeIsPostMinusPre():
    rows = []
    for step, vectorReward, weights in [
        (0, [1.0, 0.0, 0.0], [0.34, 0.33, 0.33]),
        (1, [1.0, 0.0, 0.0], [0.34, 0.33, 0.33]),
        (2, [0.0, 1.0, 0.0], [0.10, 0.80, 0.10]),
        (3, [0.0, 1.0, 0.0], [0.10, 0.80, 0.10]),
    ]:
        rows.append(
            _stepRow(
                scenarioId="abrupt_balanced_to_strong_nutrition",
                targetRegime="strong_nutrition",
                step=step,
                action=step,
                vectorReward=vectorReward,
                weights=weights,
                shiftStep=2,
            )
        )
    row = summariseStepLogs(pd.DataFrame(rows), recoveryWindow=1, recoveryThreshold=0.9).iloc[0]

    assert np.isclose(row["targetWeightedRewardBeforeShift"], 0.10)
    assert np.isclose(row["targetWeightedRewardAfterShift"], 0.80)
    assert np.isclose(row["targetWeightedImmediateChange"], 0.70)


def testFullEpisodeTargetRescoringUsesFinalTargetUtility():
    rows = []
    for step, vectorReward, weights in [
        (0, [1.0, 0.0, 0.0], [0.34, 0.33, 0.33]),
        (1, [0.0, 1.0, 0.0], [0.34, 0.33, 0.33]),
        (2, [0.0, 1.0, 0.0], [0.10, 0.80, 0.10]),
        (3, [0.0, 0.0, 1.0], [0.10, 0.80, 0.10]),
    ]:
        rows.append(
            _stepRow(
                scenarioId="abrupt_balanced_to_strong_nutrition",
                targetRegime="strong_nutrition",
                step=step,
                action=step,
                vectorReward=vectorReward,
                weights=weights,
                shiftStep=2,
            )
        )

    rescoredFrame = addTargetRescoredReward(pd.DataFrame(rows)).sort_values("step")

    assert np.allclose(rescoredFrame[["targetWCost", "targetWNutrition", "targetWWaste"]], [0.1, 0.8, 0.1])
    assert np.allclose(rescoredFrame["targetRescoredReward"], [0.1, 0.8, 0.8, 0.1])
    activeFrame = rescoredFrame[rescoredFrame["step"] >= 2]
    assert np.allclose(activeFrame["targetRescoredReward"], activeFrame["scalarReward"])


def testShiftTrajectoryProfileAggregatesEpisodesWithinSeedBeforeRuns():
    rows = []
    # Unequal episode counts make a pooled-episode mean differ from a seed-first mean.
    for seed, episodeValues in [(1, [0.0]), (2, [3.0, 3.0, 3.0])]:
        for episode, costReward in enumerate(episodeValues):
            for step in [0, 1, 2]:
                rows.append(
                    _stepRow(
                        seed=seed,
                        episode=episode,
                        step=step,
                        vectorReward=[costReward, 0.0, 0.0],
                        weights=[0.8, 0.1, 0.1],
                        shiftStep=0,
                        evalEnvSeed=1000 + seed * 10 + episode,
                    )
                )

    profileFrame = makeShiftTrajectoryProfile(pd.DataFrame(rows))
    row = profileFrame[(profileFrame["modelName"] == "pc_dqn") & (profileFrame["step"] == 0)].iloc[0]

    # Seed 1 target utility = 0.0; seed 2 = 2.4; seed-first mean = 1.2.
    assert np.isclose(row["targetRescoredReward_mean"], 1.2)
    assert row["n_runs"] == 2


def testGradualSourceBoundaryIncludesStepSeven():
    rows = []
    for step in range(21):
        rows.append(
            _stepRow(
                scenarioId="gradual_balanced_to_strong_cost",
                scenarioName="gradual",
                targetRegime="strong_cost",
                step=step,
                action=step % 3,
                vectorReward=[0.0, 0.0, 0.0] if step == 7 else [1.0, 0.0, 0.0],
                weights=[0.34, 0.33, 0.33] if step <= 7 else ([0.8, 0.1, 0.1] if step >= 14 else [0.5, 0.25, 0.25]),
                shiftStep=7,
                shiftEndStep=14,
            )
        )
    row = summariseStepLogs(pd.DataFrame(rows), recoveryWindow=1, recoveryThreshold=0.9).iloc[0]

    assert np.isclose(row["targetWeightedRewardBeforeShift"], 0.7)


def testInitialDeficitCanBePresentWithoutRecoveryRequirement():
    rows = []
    for step in range(6):
        reward = 1.0 if step < 3 else 0.91
        rows.append(
            _stepRow(
                step=step,
                action=step,
                vectorReward=[reward, 0.0, 0.0],
                weights=[1.0, 0.0, 0.0],
                shiftStep=3,
            )
        )
    row = summariseStepLogs(pd.DataFrame(rows), recoveryWindow=1, recoveryThreshold=0.9).iloc[0]

    assert bool(row["initialDeficitPresent"]) is True
    assert bool(row["recoveryRequired"]) is False
    assert bool(row["recoveryObserved"]) is False
    assert pd.isna(row["recoveryTimeWhenRequired"])
    assert row["targetWeightedDeficitArea"] == 0.0


def testShiftDriftPoolsEpisodesWithinSeedAndUsesSlotDistributions():
    rows = []
    slots = ["breakfast", "lunch", "dinner"]
    for episode in range(2):
        for step in range(6):
            slot = slots[step % 3]
            rows.append(
                _stepRow(
                    episode=episode,
                    step=step,
                    slot=slot,
                    action=step % 3 if step < 3 else (step + 1) % 3,
                    category="source" if step < 3 else "target",
                    shiftStep=3,
                )
            )
            rows.append(
                _stepRow(
                    scenarioId="fixed_balanced",
                    scenarioName="fixed",
                    targetRegime="balanced",
                    episode=episode,
                    step=step,
                    slot=slot,
                    action=step % 3,
                    category="source",
                    shiftStep=-1,
                    weights=[0.34, 0.33, 0.33],
                )
            )
    driftFrame = makeShiftDriftFrame(pd.DataFrame(rows))
    row = driftFrame.iloc[0]

    assert row["pooledEpisodeCount"] == 2
    assert 0.0 <= row["slotActionDriftL1"] <= 2.0
    assert row["categoryDriftL1"] == 2.0
    assert row["fixedBalancedTemporalSlotActionDriftL1"] == 0.0
    assert row["slotActionDriftExcessOverFixedTemporal"] == row["slotActionDriftL1"]


def testPostTargetSpecialistGapUsesOnlyFullyActiveTargetPhase():
    rows = []
    for modelName, reward in [("fixed_strong_cost", 0.9), ("pc_dqn", 0.6)]:
        for episode in range(2):
            for step in range(5):
                rows.append(
                    _stepRow(
                        modelName=modelName,
                        modelType="fixed_weight" if modelName.startswith("fixed_") else "preference_conditioned",
                        episode=episode,
                        step=step,
                        action=step,
                        vectorReward=[0.2, 0.2, 0.2] if step < 2 else [reward, 0.0, 0.0],
                        weights=[0.34, 0.33, 0.33] if step < 2 else [0.8, 0.1, 0.1],
                        shiftStep=2,
                    )
                )
    gapFrame = makePostTargetSpecialistGapFrame(pd.DataFrame(rows))
    pcRow = gapFrame[gapFrame["modelName"] == "pc_dqn"].iloc[0]

    assert np.isclose(pcRow["specialistPostTargetMeanReward"], 0.72)
    assert np.isclose(pcRow["testedPostTargetMeanReward"], 0.48)
    assert np.isclose(pcRow["postTargetSpecialistGapMean"], 0.24)


def testRecoverySensitivityUsesConfiguredThresholds():
    rows = []
    for step in range(6):
        rows.append(
            _stepRow(
                step=step,
                action=step,
                vectorReward=[0.9, 0.0, 0.0] if step < 3 else [0.4 + 0.1 * (step - 3), 0.0, 0.0],
                weights=[0.34, 0.33, 0.33] if step < 3 else [0.8, 0.1, 0.1],
                shiftStep=3,
            )
        )
    sensitivityFrame = makeRecoverySensitivity(pd.DataFrame(rows), thresholds=[0.85, 0.90, 0.95], recoveryWindow=2)

    assert set(sensitivityFrame["recovery_threshold"]) == {0.85, 0.90, 0.95}
    assert "recoveryTimeWhenRequired_mean" in sensitivityFrame.columns
    assert "initialDeficitPresentShare_mean" in sensitivityFrame.columns
    assert "initialPerformanceDeficit_mean" in sensitivityFrame.columns
    assert sensitivityFrame.iloc[0]["n_runs"] == 1


def testGradualTransitionProfileUsesOnlyPartialTransitionSteps():
    rows = []
    for seed in [1, 2]:
        for episode in range(2):
            for step in range(8):
                rows.append(
                    _stepRow(
                        seed=seed,
                        episode=episode,
                        scenarioId="gradual_balanced_to_strong_nutrition",
                        scenarioName="gradual",
                        targetRegime="strong_nutrition",
                        shiftStep=2,
                        shiftEndStep=6,
                        step=step,
                        action=step,
                        vectorReward=[0.1, 0.5 + 0.01 * seed, 0.1],
                        weights=[0.34, 0.33, 0.33] if step <= 2 else ([0.1, 0.8, 0.1] if step >= 6 else [0.2, 0.6, 0.2]),
                    )
                )
    profileFrame = makeGradualTransitionProfile(pd.DataFrame(rows))

    assert sorted(profileFrame["step"].unique()) == [3, 4, 5]
    assert set(profileFrame["n_runs"]) == {2}
    assert "transitionTargetRescoredReward_mean" in profileFrame.columns
    assert "transitionScalarRewardEpisodeStd_mean" in profileFrame.columns


def testOptionalShockScenarioIsIsolatedBehindFlag():
    config = {
        "environment": {"episodeDays": 7, "mealsPerDay": 3},
        "preferenceRegimes": {
            "balanced": [0.34, 0.33, 0.33],
            "strong_nutrition": [0.10, 0.80, 0.10],
        },
        "evaluation": {
            "fixedRegimes": [],
            "abruptTargets": [],
            "gradualTargets": [],
            "shockTargets": ["strong_nutrition"],
            "shockStartStep": 11,
            "shockEndStep": 16,
        },
    }
    assert buildEvaluationScenarios(config) == []

    config["evaluation"]["enableShockEvaluation"] = True
    scenario = buildEvaluationScenarios(config)[0]
    schedule = np.asarray(scenario["schedule"])

    assert scenario["scenarioName"] == "shock"
    assert np.allclose(schedule[10], [0.34, 0.33, 0.33])
    assert np.allclose(schedule[11], [0.10, 0.80, 0.10])
    assert np.allclose(schedule[15], [0.10, 0.80, 0.10])
    assert np.allclose(schedule[16], [0.34, 0.33, 0.33])


def testEvaluationScenarioMetadataIsStableAndDescriptive():
    config = {
        "environment": {"episodeDays": 7, "mealsPerDay": 3},
        "preferenceRegimes": {
            "balanced": [0.34, 0.33, 0.33],
            "strong_nutrition": [0.10, 0.80, 0.10],
        },
        "evaluation": {
            "fixedRegimes": ["balanced"],
            "abruptTargets": ["strong_nutrition"],
            "gradualTargets": ["strong_nutrition"],
        },
    }
    scenarios = buildEvaluationScenarios(config)
    scenarioIds = [scenario["scenarioId"] for scenario in scenarios]

    assert scenarioIds == [
        "fixed_balanced",
        "abrupt_balanced_to_strong_nutrition",
        "gradual_balanced_to_strong_nutrition",
    ]
    assert scenarios[1]["scenarioType"] == "abrupt"
    assert scenarios[1]["sourceRegime"] == "balanced"
    assert scenarios[1]["targetRegime"] == "strong_nutrition"


def testEvalEnvSeedDoesNotDependOnModelName():
    scenarioId = "abrupt_balanced_to_strong_nutrition"
    firstSeed = makeEvalEnvSeed(evalSeed=101, scenarioId=scenarioId, evalEpisodeId=3)
    secondSeed = makeEvalEnvSeed(evalSeed=101, scenarioId=scenarioId, evalEpisodeId=3)
    differentEpisodeSeed = makeEvalEnvSeed(evalSeed=101, scenarioId=scenarioId, evalEpisodeId=4)

    assert firstSeed == secondSeed
    assert firstSeed != differentEpisodeSeed


def testFinalV2ConfigResolvesToStoredFinalRunConfig():
    config = loadConfig("configs/final_v2.yaml")
    storedConfig = loadYaml(Path("outputs") / "results" / FINAL_RUN_ID / "resolvedConfig.yaml")

    assert config == storedConfig


def testCheckpointResolverAcceptsWindowsAndPosixRelativePaths(tmp_path):
    projectRoot = tmp_path
    windowsPath = resolveCheckpointPath(projectRoot, "outputs\\checkpoints\\run\\model.pt")
    posixPath = resolveCheckpointPath(projectRoot, "outputs/checkpoints/run/model.pt")

    assert PurePosixPath(windowsPath.relative_to(projectRoot).as_posix()) == PurePosixPath("outputs/checkpoints/run/model.pt")
    assert PurePosixPath(posixPath.relative_to(projectRoot).as_posix()) == PurePosixPath("outputs/checkpoints/run/model.pt")


def testAggregationReportsNRuns():
    frame = pd.DataFrame(
        [
            {
                "runId": "test",
                "phase": "eval",
                "modelName": "pc_dqn",
                "modelType": "preference_conditioned",
                "seed": seed,
                "episode": 0,
                "scenarioName": "fixed",
                "regimeName": "balanced",
                "targetRegime": "balanced",
                "shiftStep": -1,
                "totalScalarReward": reward,
            }
            for seed, reward in [(1, 10.0), (2, 12.0), (3, 14.0)]
        ]
    )
    summaryFrame = summariseAcrossSeeds(frame)

    assert summaryFrame.iloc[0]["n_runs"] == 3
    assert "totalScalarReward_mean" in summaryFrame.columns
    assert "totalScalarReward_std" in summaryFrame.columns


def testSeedLevelReportAggregationUsesRunsNotEpisodes():
    frame = pd.DataFrame(
        [
            {"modelName": "pc_dqn", "modelType": "preference_conditioned", "regimeName": "balanced", "seed": 1, "totalScalarReward": 10.0},
            {"modelName": "pc_dqn", "modelType": "preference_conditioned", "regimeName": "balanced", "seed": 1, "totalScalarReward": 12.0},
            {"modelName": "pc_dqn", "modelType": "preference_conditioned", "regimeName": "balanced", "seed": 2, "totalScalarReward": 20.0},
        ]
    )
    summaryFrame = _seedLevelSummary(frame, ["modelName", "modelType", "regimeName"], ["totalScalarReward"])

    assert summaryFrame.iloc[0]["n_runs"] == 2
    assert summaryFrame.iloc[0]["totalScalarReward_mean"] == 15.5
    assert "totalScalarReward_meanStd" in summaryFrame.columns


def testReportTablesAreWrittenWithCorrectedNames(tmp_path):
    evalEpisodeFrame = pd.DataFrame(
        [
            {
                "phase": "eval",
                "modelName": "pc_dqn",
                "modelType": "preference_conditioned",
                "seed": 1,
                "episode": 0,
                "evalEpisodeId": 0,
                "evalEnvSeed": 10,
                "scenarioId": "fixed_balanced",
                "scenarioName": "fixed",
                "scenarioType": "fixed",
                "sourceRegime": "balanced",
                "regimeName": "balanced",
                "targetRegime": "balanced",
                "shiftStep": -1,
                "shiftEndStep": -1,
                "totalScalarReward": 10.0,
                "totalCostReward": 3.0,
                "totalNutritionReward": 4.0,
                "totalWasteReward": 3.0,
                "repetitionRate": 0.1,
                "validActionRate": 1.0,
                "isPairedEmpiricalNonDominated": True,
            },
            {
                "phase": "eval",
                "modelName": "pc_dqn",
                "modelType": "preference_conditioned",
                "seed": 1,
                "episode": 0,
                "evalEpisodeId": 0,
                "evalEnvSeed": 11,
                "scenarioId": "abrupt_balanced_to_strong_cost",
                "scenarioName": "abrupt",
                "scenarioType": "abrupt",
                "sourceRegime": "balanced",
                "regimeName": "balanced",
                "targetRegime": "strong_cost",
                "shiftStep": 11,
                "shiftEndStep": -1,
                "totalScalarReward": 9.0,
                "totalCostReward": 3.5,
                "totalNutritionReward": 3.0,
                "totalWasteReward": 2.5,
                "targetWeightedImmediateChange": -0.1,
                "recoveryRequired": True,
                "recoveryObserved": True,
                "recoveryTimeWhenRequired": 2.0,
                "initialPerformanceDeficit": 0.1,
                "targetWeightedDeficitArea": 0.3,
                "sameSlotSwitchRate": 0.8,
                "isPairedEmpiricalNonDominated": False,
            },
            {
                "phase": "eval",
                "modelName": "random_valid",
                "modelType": "baseline",
                "seed": 1,
                "episode": 0,
                "evalEpisodeId": 0,
                "evalEnvSeed": 11,
                "scenarioId": "abrupt_balanced_to_strong_cost",
                "scenarioName": "abrupt",
                "scenarioType": "abrupt",
                "sourceRegime": "balanced",
                "regimeName": "balanced",
                "targetRegime": "strong_cost",
                "shiftStep": 11,
                "shiftEndStep": -1,
                "totalScalarReward": 7.0,
                "totalCostReward": 2.5,
                "totalNutritionReward": 3.0,
                "totalWasteReward": 2.0,
                "targetWeightedImmediateChange": -0.2,
                "recoveryRequired": True,
                "recoveryObserved": False,
                "initialPerformanceDeficit": 0.2,
                "targetWeightedDeficitArea": 0.5,
                "isPairedEmpiricalNonDominated": False,
            },
            {
                "phase": "eval",
                "modelName": "fixed_strong_cost",
                "modelType": "fixed_weight",
                "seed": 1,
                "episode": 0,
                "evalEpisodeId": 0,
                "evalEnvSeed": 11,
                "scenarioId": "abrupt_balanced_to_strong_cost",
                "scenarioName": "abrupt",
                "scenarioType": "abrupt",
                "sourceRegime": "balanced",
                "regimeName": "balanced",
                "targetRegime": "strong_cost",
                "shiftStep": 11,
                "shiftEndStep": -1,
                "totalScalarReward": 10.0,
                "totalCostReward": 4.0,
                "totalNutritionReward": 2.0,
                "totalWasteReward": 2.0,
                "targetWeightedImmediateChange": 0.05,
                "recoveryRequired": False,
                "recoveryObserved": False,
                "initialPerformanceDeficit": 0.0,
                "targetWeightedDeficitArea": 0.0,
                "isPairedEmpiricalNonDominated": True,
            },
        ]
    )
    recoveryFrame = pd.DataFrame(
        [
            {
                "phase": "eval",
                "modelName": "pc_dqn",
                "modelType": "preference_conditioned",
                "scenarioId": "abrupt_balanced_to_strong_cost",
                "scenarioName": "abrupt",
                "scenarioType": "abrupt",
                "sourceRegime": "balanced",
                "regimeName": "balanced",
                "targetRegime": "strong_cost",
                "shiftStep": 11,
                "shiftEndStep": -1,
                "recovery_threshold": 0.90,
                "recoveryRequiredShare_mean": 1.0,
                "recoveryRequiredShare_std": 0.0,
                "recoveryObservedShare_mean": 1.0,
                "recoveryObservedShare_std": 0.0,
                "recoveryTimeWhenRequired_mean": 2.0,
                "recoveryTimeWhenRequired_std": 0.0,
                "initialPerformanceDeficit_mean": 0.1,
                "initialPerformanceDeficit_std": 0.0,
                "targetWeightedDeficitArea_mean": 0.3,
                "targetWeightedDeficitArea_std": 0.0,
                "targetWeightedImmediateChange_mean": -0.1,
                "targetWeightedImmediateChange_std": 0.0,
                "episode_count": 1,
                "n_runs": 1,
            }
        ]
    )
    shiftDriftFrame = pd.DataFrame(
        [
            {
                "phase": "eval",
                "modelName": modelName,
                "modelType": modelType,
                "seed": 1,
                "scenarioId": "abrupt_balanced_to_strong_cost",
                "scenarioName": "abrupt",
                "scenarioType": "abrupt",
                "sourceRegime": "balanced",
                "regimeName": "balanced",
                "targetRegime": "strong_cost",
                "shiftStep": 11,
                "shiftEndStep": -1,
                "slotActionDriftL1": drift,
                "categoryDriftL1": drift / 2,
                "fixedBalancedTemporalSlotActionDriftL1": 0.1,
                "fixedBalancedTemporalCategoryDriftL1": 0.05,
                "slotActionDriftExcessOverFixedTemporal": drift - 0.1,
                "categoryDriftExcessOverFixedTemporal": drift / 2 - 0.05,
            }
            for modelName, modelType, drift in [
                ("pc_dqn", "preference_conditioned", 0.4),
                ("random_valid", "baseline", 0.5),
                ("fixed_strong_cost", "fixed_weight", 0.2),
            ]
        ]
    )
    specialistGapFrame = pd.DataFrame(
        [
            {
                "phase": "eval",
                "modelName": modelName,
                "modelType": modelType,
                "seed": 1,
                "scenarioId": "abrupt_balanced_to_strong_cost",
                "scenarioName": "abrupt",
                "scenarioType": "abrupt",
                "sourceRegime": "balanced",
                "regimeName": "balanced",
                "targetRegime": "strong_cost",
                "shiftStep": 11,
                "shiftEndStep": -1,
                "testedPostTargetMeanReward": tested,
                "specialistModelName": "fixed_strong_cost",
                "specialistPostTargetMeanReward": 0.8,
                "postTargetSpecialistGapMean": 0.8 - tested,
            }
            for modelName, modelType, tested in [
                ("pc_dqn", "preference_conditioned", 0.6),
                ("random_valid", "baseline", 0.4),
                ("fixed_strong_cost", "fixed_weight", 0.8),
            ]
        ]
    )
    gradualFrame = pd.DataFrame()

    runPaths = {"tablesDir": tmp_path}
    reportTables = _makeReportTables(
        runPaths,
        evalEpisodeFrame,
        recoveryFrame,
        shiftDriftFrame=shiftDriftFrame,
        specialistGapFrame=specialistGapFrame,
        gradualTransitionFrame=gradualFrame,
        rawEvalEpisodeFrame=evalEpisodeFrame,
    )

    assert "report_fixed_preferences" in reportTables
    assert (tmp_path / "report_paired_non_dominance.csv").exists()
    assert (tmp_path / "report_paired_non_dominance_by_scenario_type.csv").exists()
    assert (tmp_path / "report_shift_stability.md").exists()
    assert (tmp_path / "report_recovery_sensitivity.csv").exists()
    assert (tmp_path / "report_key_results.csv").exists()
    assert (tmp_path / "diagnostic_legacy_shift_metrics.csv").exists()
    assert not reportTables["report_pc_comparisons"].empty
    assert "policyDriftL1_mean" not in reportTables["report_shift_stability"].columns
    assert "targetWeightedRewardDrop_mean" not in reportTables["report_key_results"].columns


def testMarkdownReportTablesRoundNumbers(tmp_path):
    outputPath = tmp_path / "table.md"
    _writeMarkdown(outputPath, pd.DataFrame([{"metric": "return", "value": 1.23456}]))
    text = outputPath.read_text(encoding="utf-8")

    assert "1.235" in text
    assert "1.23456" not in text


def testFilteredShiftPlotCreatesFile(tmp_path):
    stepFrame = pd.DataFrame(
        [
            {
                "scenarioName": "abrupt",
                "targetRegime": "strong_nutrition",
                "regimeName": "balanced",
                "modelName": modelName,
                "seed": seed,
                "step": step,
                "scalarReward": 0.4 + 0.03 * step + 0.01 * seed,
            }
            for seed in [1, 2]
            for modelName in ["pc_dqn", "fixed_strong_nutrition", "random_valid"]
            for step in range(3)
        ]
    )
    runPaths = {"plotsDir": tmp_path}
    plotPath = plotFilteredShifts(
        runPaths,
        modelNames=["pc_dqn", "fixed_strong_nutrition"],
        scenarioNames=["abrupt"],
        targetRegimes=["strong_nutrition"],
        outputName="filtered.png",
        stepFrame=stepFrame,
    )

    assert plotPath.exists()


def testReportShiftPlotCreatesPngAndPdf(tmp_path):
    stepRows = []
    for seed in [1, 2]:
        for modelName in ["pc_dqn", "fixed_strong_nutrition"]:
            for step in range(4):
                stepRows.append(
                    {
                        "modelName": modelName,
                        "seed": seed,
                        "scenarioName": "abrupt",
                        "targetRegime": "strong_nutrition",
                        "shiftStep": 2,
                        "step": step,
                        "scalarReward": 0.4 + 0.02 * step + 0.01 * seed,
                        "wCost": 0.34 if step < 2 else 0.10,
                        "wNutrition": 0.33 if step < 2 else 0.80,
                        "wWaste": 0.33 if step < 2 else 0.10,
                    }
                )
    runPaths = {"plotsDir": tmp_path}
    plotPaths = plotReportShiftComparison(
        runPaths,
        modelNames=["pc_dqn", "fixed_strong_nutrition"],
        scenarioName="abrupt",
        targetRegime="strong_nutrition",
        outputName="report_shift_test",
        title="Test shift plot",
        stepFrame=pd.DataFrame(stepRows),
    )

    assert (tmp_path / "report_shift_test.png") in plotPaths
    assert (tmp_path / "report_shift_test.pdf") in plotPaths
    assert (tmp_path / "report_shift_test.png").exists()


def testPairedNonDominanceAndGradualPlotsCreatePngAndPdf(tmp_path):
    tablesDir = tmp_path / "tables"
    plotsDir = tmp_path / "plots"
    tablesDir.mkdir()
    pd.DataFrame(
        [
            {
                "modelLabel": "PC-DQN",
                "modelName": "pc_dqn",
                "modelType": "preference_conditioned",
                "scenarioGroup": "fixed",
                "pairedEmpiricalNonDominatedShare_mean": 0.7,
                "pairedEmpiricalNonDominatedShare_std": 0.1,
            },
            {
                "modelLabel": "PC-DQN",
                "modelName": "pc_dqn",
                "modelType": "preference_conditioned",
                "scenarioGroup": "shift",
                "pairedEmpiricalNonDominatedShare_mean": 0.5,
                "pairedEmpiricalNonDominatedShare_std": 0.2,
            },
        ]
    ).to_csv(tablesDir / "report_paired_non_dominance_by_scenario_type.csv", index=False)
    pd.DataFrame(
        [
            {
                "modelLabel": "PC-DQN",
                "modelName": "pc_dqn",
                "targetRegime": "strong_nutrition",
                "step": step,
                "transitionTargetRescoredReward_mean": 0.4 + 0.02 * step,
                "transitionTargetRescoredReward_std": 0.01,
            }
            for step in [8, 9]
        ]
    ).to_csv(tablesDir / "report_gradual_transition_profile.csv", index=False)

    dominancePaths = plotReportPairedNonDominance({"tablesDir": tablesDir, "plotsDir": plotsDir})
    gradualPaths = plotReportGradualTransitionProfile({"tablesDir": tablesDir, "plotsDir": plotsDir})

    assert (plotsDir / "report_paired_non_dominance.png") in dominancePaths
    assert (plotsDir / "report_gradual_transition_profile.pdf") in gradualPaths


def testFinalReportPlotsCreatePngAndPdf(tmp_path):
    tablesDir = tmp_path / "tables"
    plotsDir = tmp_path / "plots"
    tablesDir.mkdir()

    fixedRegimes = [
        "balanced",
        "mild_cost",
        "strong_cost",
        "mild_nutrition",
        "strong_nutrition",
        "mild_waste",
        "strong_waste",
    ]
    pd.DataFrame(
        [
            {
                "modelName": "pc_dqn",
                "regimeName": regime,
                "totalCostReward_mean": 10.0 + index,
                "totalCostReward_std": 0.1,
                "totalNutritionReward_mean": 15.0 - 0.2 * index,
                "totalNutritionReward_std": 0.1,
                "totalWasteReward_mean": 3.0 + 0.1 * index,
                "totalWasteReward_std": 0.05,
            }
            for index, regime in enumerate(fixedRegimes)
        ]
    ).to_csv(tablesDir / "report_fixed_preferences.csv", index=False)

    trajectoryRows = []
    transitionRows = []
    shiftRows = []
    for scenarioName, shiftStep, shiftEndStep in [("abrupt", 11, -1), ("gradual", 7, 14)]:
        for targetRegime in ["strong_cost", "strong_nutrition", "strong_waste"]:
            scenarioId = f"{scenarioName}_balanced_to_{targetRegime}"
            specialistName = f"fixed_{targetRegime}"
            for modelName in ["pc_dqn", specialistName]:
                for step in range(21):
                    trajectoryRows.append(
                        {
                            "modelName": modelName,
                            "scenarioId": scenarioId,
                            "scenarioName": scenarioName,
                            "targetRegime": targetRegime,
                            "shiftStep": shiftStep,
                            "shiftEndStep": shiftEndStep,
                            "step": step,
                            "targetRescoredReward_mean": 0.4 + 0.01 * step,
                            "targetRescoredReward_std": 0.02,
                        }
                    )
            shiftRows.append(
                {
                    "scenarioId": scenarioId,
                    "scenarioName": scenarioName,
                    "targetRegime": targetRegime,
                    "targetWeightedImmediateChange_mean": 0.05,
                    "targetWeightedImmediateChange_std": 0.01,
                    "slotActionDriftExcessOverFixedTemporal_mean": 0.2,
                    "slotActionDriftExcessOverFixedTemporal_std": 0.02,
                    "targetWeightedDeficitArea_mean": 0.1,
                    "targetWeightedDeficitArea_std": 0.02,
                    "postTargetSpecialistGapMean_mean": 0.01,
                    "postTargetSpecialistGapMean_std": 0.01,
                }
            )
            if scenarioName == "gradual":
                for step in range(8, 14):
                    transitionRows.append(
                        {
                            "modelName": "pc_dqn",
                            "targetRegime": targetRegime,
                            "step": step,
                            "transitionCostReward_mean": 0.4,
                            "transitionNutritionReward_mean": 0.5,
                            "transitionWasteReward_mean": 0.3,
                            "transitionTargetRescoredReward_mean": 0.45,
                            "transitionTargetRescoredReward_std": 0.02,
                        }
                    )

    pd.DataFrame(trajectoryRows).to_csv(tablesDir / "report_shift_trajectory_profile.csv", index=False)
    pd.DataFrame(transitionRows).to_csv(tablesDir / "report_gradual_transition_profile.csv", index=False)
    pd.DataFrame(shiftRows).to_csv(tablesDir / "report_shift_pc_main.csv", index=False)
    pd.DataFrame(
        [
            {
                "modelName": modelName,
                "scenarioId": scenarioId,
                "pairedEmpiricalNonDominatedShare_mean": value,
            }
            for modelName, value in [("pc_dqn", 0.6), ("random_valid", 0.4)]
            for scenarioId in ["fixed_balanced", "abrupt_balanced_to_strong_cost"]
        ]
    ).to_csv(tablesDir / "report_paired_non_dominance.csv", index=False)

    runPaths = {"tablesDir": tablesDir, "plotsDir": plotsDir}
    createdPaths = []
    createdPaths.extend(plotReportFixedObjectiveResponse(runPaths))
    createdPaths.extend(plotReportAbruptTargetRescored(runPaths))
    createdPaths.extend(plotReportGradualTargetResponse(runPaths))
    createdPaths.extend(plotReportMultidimensionalShiftProfile(runPaths))
    createdPaths.extend(plotReportPairedNonDominanceHeatmap(runPaths))

    expectedStems = [
        "report_fixed_objective_response",
        "report_abrupt_target_rescored",
        "report_gradual_target_response",
        "report_multidimensional_shift_profile",
        "report_paired_non_dominance_heatmap",
    ]
    for stem in expectedStems:
        assert plotsDir / f"{stem}.png" in createdPaths
        assert plotsDir / f"{stem}.pdf" in createdPaths
        assert (plotsDir / f"{stem}.png").exists()
        assert (plotsDir / f"{stem}.pdf").exists()


def testArtifactCheckerFindsMissingAndCompleteRun(tmp_path):
    runPaths = {
        "projectRoot": tmp_path,
        "logsDir": tmp_path / "logs",
        "tablesDir": tmp_path / "tables",
        "plotsDir": tmp_path / "plots",
        "resultsDir": tmp_path / "results",
        "checkpointsDir": tmp_path / "checkpoints",
        "runId": "test-run",
    }
    for folderPath in [value for key, value in runPaths.items() if key.endswith("Dir")]:
        folderPath.mkdir()
    assert validateRunArtifacts(runPaths)

    requiredFiles = [
        runPaths["logsDir"] / "train_episode_logs.csv",
        runPaths["logsDir"] / "eval_episode_logs.csv",
        runPaths["logsDir"] / "eval_step_logs.csv",
        runPaths["logsDir"] / "meal_catalogue.csv",
        runPaths["tablesDir"] / "report_fixed_preferences.csv",
        runPaths["tablesDir"] / "report_shift_stability.csv",
        runPaths["tablesDir"] / "report_recovery_sensitivity.csv",
        runPaths["tablesDir"] / "report_paired_non_dominance.csv",
        runPaths["tablesDir"] / "report_paired_non_dominance_by_scenario_type.csv",
        runPaths["tablesDir"] / "report_gradual_transition_profile.csv",
        runPaths["tablesDir"] / "report_shift_trajectory_profile.csv",
        runPaths["tablesDir"] / "report_fixed_tradeoffs_main.csv",
        runPaths["tablesDir"] / "report_fixed_comparators_main.csv",
        runPaths["tablesDir"] / "report_shift_pc_main.csv",
        runPaths["tablesDir"] / "report_recovery_waste_sensitivity.csv",
        runPaths["tablesDir"] / "report_metric_complementarity.csv",
        runPaths["tablesDir"] / "report_pc_comparisons.csv",
        runPaths["tablesDir"] / "report_seed_consistency.csv",
        runPaths["tablesDir"] / "report_stability_summary.csv",
        runPaths["tablesDir"] / "report_key_results.csv",
        runPaths["tablesDir"] / "report_model_labels.csv",
        runPaths["tablesDir"] / "diagnostic_legacy_shift_metrics.csv",
        runPaths["resultsDir"] / "resolvedConfig.yaml",
        runPaths["resultsDir"] / "run_manifest.json",
        runPaths["checkpointsDir"] / "model_manifest.csv",
    ]
    plotNames = [
        "report_fixed_objective_response",
        "report_abrupt_target_rescored",
        "report_gradual_target_response",
        "report_multidimensional_shift_profile",
        "report_paired_non_dominance_heatmap",
    ]
    for filePath in requiredFiles:
        if filePath.name == "report_shift_stability.csv":
            pd.DataFrame(
                [
                    {
                        "targetWeightedImmediateChange_mean": -0.1,
                        "recoveryRequired_mean": 1.0,
                        "recoveryObserved_mean": 1.0,
                        "initialDeficitPresent_mean": 1.0,
                        "recoveryTimeWhenRequired_mean": 1.0,
                        "initialPerformanceDeficit_mean": 0.1,
                        "targetWeightedDeficitArea_mean": 0.2,
                        "categoryDriftL1_mean": 0.2,
                        "slotActionDriftL1_mean": 0.3,
                        "fixedBalancedTemporalSlotActionDriftL1_mean": 0.1,
                        "slotActionDriftExcessOverFixedTemporal_mean": 0.2,
                        "sameSlotSwitchRate_mean": 0.4,
                        "postTargetSpecialistGapMean_mean": 0.5,
                    }
                ]
            ).to_csv(filePath, index=False)
        elif filePath.name == "report_key_results.csv":
            pd.DataFrame(
                [
                    {
                        "totalScalarReward_mean": 10.0,
                        "totalCostReward_mean": 3.0,
                        "totalNutritionReward_mean": 4.0,
                        "totalWasteReward_mean": 3.0,
                        "slotActionDriftL1_mean": 0.3,
                        "categoryDriftL1_mean": 0.2,
                        "targetWeightedImmediateChange_mean": -0.1,
                        "initialDeficitPresent_mean": 1.0,
                        "recoveryTimeWhenRequired_mean": 1.0,
                        "postTargetSpecialistGapMean_mean": 0.5,
                    }
                ]
            ).to_csv(filePath, index=False)
        else:
            filePath.write_text("ok\n", encoding="utf-8")
    for plotName in plotNames:
        (runPaths["plotsDir"] / f"{plotName}.png").write_text("ok\n", encoding="utf-8")
        (runPaths["plotsDir"] / f"{plotName}.pdf").write_text("ok\n", encoding="utf-8")
    writeIntegrityManifest(runPaths)

    assert validateRunArtifacts(runPaths) == []


def testFinalRunDimensionsAndRawValidity():
    logsDir = Path("outputs") / "logs" / FINAL_RUN_ID
    episodeFrame = pd.read_csv(logsDir / "eval_episode_logs.csv")
    stepFrame = pd.read_csv(logsDir / "eval_step_logs.csv")

    assert episodeFrame["seed"].nunique() == 5
    assert episodeFrame["scenarioId"].nunique() == 13
    assert len(episodeFrame) == 13650
    assert len(stepFrame) == 286650
    assert episodeFrame.groupby(["modelName", "seed", "scenarioId"]).size().min() == 30
    assert episodeFrame.groupby(["modelName", "seed", "scenarioId"]).size().max() == 30
    stepCounts = stepFrame.groupby(["modelName", "seed", "scenarioId", "evalEpisodeId", "evalEnvSeed"]).size()
    assert stepCounts.min() == 21
    assert stepCounts.max() == 21
    assert bool(stepFrame["isValidAction"].all())
    assert bool((stepFrame["slot"] == stepFrame["mealType"]).all())
