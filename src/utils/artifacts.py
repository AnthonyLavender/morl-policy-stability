from pathlib import Path
import pandas as pd
import numpy as np

from src.experiments.evaluate import buildEvaluationScenarios, resolveCheckpointPath
from src.utils.config import loadYaml
from src.utils.integrity import validateIntegrityManifest


REQUIRED_LOG_FILES = [
    "train_episode_logs.csv",
    "eval_episode_logs.csv",
    "eval_step_logs.csv",
    "meal_catalogue.csv",
]

REQUIRED_REPORT_TABLES = [
    "report_fixed_preferences.csv",
    "report_shift_stability.csv",
    "report_recovery_sensitivity.csv",
    "report_paired_non_dominance.csv",
    "report_paired_non_dominance_by_scenario_type.csv",
    "report_gradual_transition_profile.csv",
    "report_shift_trajectory_profile.csv",
    "report_fixed_tradeoffs_main.csv",
    "report_fixed_comparators_main.csv",
    "report_shift_pc_main.csv",
    "report_recovery_waste_sensitivity.csv",
    "report_metric_complementarity.csv",
    "report_pc_comparisons.csv",
    "report_seed_consistency.csv",
    "report_stability_summary.csv",
    "report_key_results.csv",
    "report_model_labels.csv",
    "diagnostic_legacy_shift_metrics.csv",
]

REQUIRED_RESULTS_FILES = [
    "resolvedConfig.yaml",
    "run_manifest.json",
    "integrity_manifest.csv",
]

REQUIRED_CHECKPOINT_FILES = [
    "model_manifest.csv",
]

REQUIRED_REPORT_PLOTS = [
    "report_fixed_objective_response.png",
    "report_abrupt_target_rescored.png",
    "report_gradual_target_response.png",
    "report_multidimensional_shift_profile.png",
    "report_paired_non_dominance_heatmap.png",
]

REQUIRED_SHIFT_STABILITY_COLUMNS = [
    "targetWeightedImmediateChange_mean",
    "recoveryRequired_mean",
    "recoveryObserved_mean",
    "initialDeficitPresent_mean",
    "recoveryTimeWhenRequired_mean",
    "initialPerformanceDeficit_mean",
    "targetWeightedDeficitArea_mean",
    "categoryDriftL1_mean",
    "slotActionDriftL1_mean",
    "fixedBalancedTemporalSlotActionDriftL1_mean",
    "slotActionDriftExcessOverFixedTemporal_mean",
    "sameSlotSwitchRate_mean",
    "postTargetSpecialistGapMean_mean",
]

REQUIRED_KEY_RESULTS_COLUMNS = [
    "totalScalarReward_mean",
    "totalCostReward_mean",
    "totalNutritionReward_mean",
    "totalWasteReward_mean",
    "slotActionDriftL1_mean",
    "categoryDriftL1_mean",
    "targetWeightedImmediateChange_mean",
    "initialDeficitPresent_mean",
    "recoveryTimeWhenRequired_mean",
    "postTargetSpecialistGapMean_mean",
]

DISALLOWED_REPORT_COLUMNS = [
    "policyDriftL1_mean",
    "targetWeightedRewardDrop_mean",
    "approximate_adaptation_regret_mean",
]

OBJECTIVE_COLUMNS = ["totalCostReward", "totalNutritionReward", "totalWasteReward"]
WEIGHT_COLUMNS = ["wCost", "wNutrition", "wWaste"]
REPORT_TABLES_REQUIRING_FIVE_RUNS = [
    "report_fixed_preferences.csv",
    "report_shift_stability.csv",
    "report_recovery_sensitivity.csv",
    "report_paired_non_dominance.csv",
    "report_paired_non_dominance_by_scenario_type.csv",
    "report_gradual_transition_profile.csv",
    "report_shift_trajectory_profile.csv",
    "report_fixed_tradeoffs_main.csv",
    "report_fixed_comparators_main.csv",
    "report_shift_pc_main.csv",
    "report_recovery_waste_sensitivity.csv",
    "report_metric_complementarity.csv",
    "report_pc_comparisons.csv",
    "report_stability_summary.csv",
    "report_key_results.csv",
]


def _appendIf(condition, failures, message):
    if condition:
        failures.append(message)


def _readCsv(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _validateStoredConfig(runPaths, resolvedConfig):
    failures = []
    storedPath = Path(runPaths["resultsDir"]) / "resolvedConfig.yaml"
    if resolvedConfig is None or not storedPath.exists():
        return failures
    storedConfig = loadYaml(storedPath)
    if storedConfig != resolvedConfig:
        failures.append(f"{storedPath}:does_not_match_resolved_default_plus_override")
    return failures


def _expectedPoliciesBySeed(manifestFrame, config):
    policiesBySeed = {}
    if manifestFrame.empty:
        return policiesBySeed
    for seed, seedFrame in manifestFrame.groupby("seed", dropna=False):
        policies = set(seedFrame["modelName"].astype(str))
        if config is not None and config.get("evaluation", {}).get("includeBaselines", True):
            policies.update(["random_valid", "greedy_immediate"])
        policiesBySeed[int(seed)] = policies
    return policiesBySeed


def _expectedTrainedDqnCount(config):
    trainingConfig = config.get("training", {}) if config is not None else {}
    seeds = config.get("seeds", []) if config is not None else []
    policyCountPerSeed = 0
    if trainingConfig.get("trainPreferenceConditioned", True):
        policyCountPerSeed += 1
    if trainingConfig.get("trainFixed", True):
        policyCountPerSeed += len(trainingConfig.get("fixedRegimes", []))
    return len(seeds) * policyCountPerSeed


def _validateRunDimensions(runPaths, config, episodeFrame, stepFrame, manifestFrame):
    failures = []
    if episodeFrame.empty or stepFrame.empty:
        return failures

    expectedSeeds = set(config.get("seeds", [])) if config is not None else set()
    expectedScenarioCount = len(buildEvaluationScenarios(config)) if config is not None else 13
    expectedEvalEpisodes = int(config.get("evaluation", {}).get("episodes", 30)) if config is not None else 30
    expectedSteps = int(config.get("environment", {}).get("episodeDays", 7)) * int(
        config.get("environment", {}).get("mealsPerDay", 3)
    ) if config is not None else 21
    policiesBySeed = _expectedPoliciesBySeed(manifestFrame, config)
    expectedPolicyInstances = sum(len(policiesBySeed.get(seed, set())) for seed in expectedSeeds)
    expectedEpisodeRows = expectedPolicyInstances * expectedScenarioCount * expectedEvalEpisodes
    expectedStepRows = expectedEpisodeRows * expectedSteps
    expectedTrainedDqns = _expectedTrainedDqnCount(config)

    if expectedSeeds:
        _appendIf(set(episodeFrame["seed"].unique()) != expectedSeeds, failures, "eval_episode_logs.csv:seeds")
    _appendIf(episodeFrame["scenarioId"].nunique() != expectedScenarioCount, failures, "eval_episode_logs.csv:scenario_count")
    _appendIf(expectedEpisodeRows > 0 and len(episodeFrame) != expectedEpisodeRows, failures, "eval_episode_logs.csv:row_count")
    _appendIf(expectedStepRows > 0 and len(stepFrame) != expectedStepRows, failures, "eval_step_logs.csv:row_count")

    conditionCounts = episodeFrame.groupby(["modelName", "seed", "scenarioId"], dropna=False).size()
    _appendIf(conditionCounts.min() != expectedEvalEpisodes or conditionCounts.max() != expectedEvalEpisodes, failures, "eval_episode_logs.csv:episodes_per_condition")

    stepCounts = stepFrame.groupby(["modelName", "seed", "scenarioId", "evalEpisodeId", "evalEnvSeed"], dropna=False).size()
    _appendIf(stepCounts.min() != expectedSteps or stepCounts.max() != expectedSteps, failures, "eval_step_logs.csv:steps_per_episode")

    episodeKeyColumns = ["modelName", "seed", "scenarioId", "evalEpisodeId", "evalEnvSeed"]
    stepKeyColumns = episodeKeyColumns + ["step"]
    _appendIf(episodeFrame.duplicated(episodeKeyColumns).any(), failures, "eval_episode_logs.csv:duplicate_episode_keys")
    _appendIf(stepFrame.duplicated(stepKeyColumns).any(), failures, "eval_step_logs.csv:duplicate_step_keys")

    if "isValidAction" in stepFrame.columns:
        _appendIf(not bool(stepFrame["isValidAction"].all()), failures, "eval_step_logs.csv:invalid_actions")
    _appendIf(not bool((stepFrame["slot"] == stepFrame["mealType"]).all()), failures, "eval_step_logs.csv:slot_consistency")
    _appendIf(not np.isfinite(stepFrame[WEIGHT_COLUMNS].to_numpy(dtype=float)).all(), failures, "eval_step_logs.csv:nonfinite_weights")
    weightSums = stepFrame[WEIGHT_COLUMNS].sum(axis=1).to_numpy(dtype=float)
    _appendIf(not np.allclose(weightSums, 1.0, atol=1e-6), failures, "eval_step_logs.csv:weight_sums")

    if config is not None:
        scheduleRows = []
        for scenario in buildEvaluationScenarios(config):
            scheduleFrame = pd.DataFrame(scenario["schedule"], columns=WEIGHT_COLUMNS)
            scheduleFrame["scenarioId"] = scenario["scenarioId"]
            scheduleFrame["step"] = scheduleFrame.index
            scheduleRows.append(scheduleFrame)
        expectedWeights = pd.concat(scheduleRows, ignore_index=True)
        mergedWeights = stepFrame[["scenarioId", "step", *WEIGHT_COLUMNS]].merge(
            expectedWeights,
            on=["scenarioId", "step"],
            how="left",
            suffixes=("", "_expected"),
        )
        for column in WEIGHT_COLUMNS:
            _appendIf(
                not np.allclose(mergedWeights[column], mergedWeights[f"{column}_expected"], atol=1e-6, equal_nan=False),
                failures,
                f"eval_step_logs.csv:{column}_schedule_mismatch",
            )

    _appendIf(expectedTrainedDqns > 0 and len(manifestFrame) != expectedTrainedDqns, failures, "model_manifest.csv:trained_dqn_count")
    _appendIf(
        not manifestFrame.empty and manifestFrame.duplicated(["modelName", "seed"]).any(),
        failures,
        "model_manifest.csv:duplicate_model_seed",
    )
    for _, row in manifestFrame.iterrows():
        checkpointPath = resolveCheckpointPath(runPaths["projectRoot"], row["checkpointPath"])
        _appendIf(not checkpointPath.exists() or checkpointPath.stat().st_size == 0, failures, f"{checkpointPath}:checkpoint_missing")

    return failures


def _validatePairedNonDominance(config, episodeFrame, manifestFrame):
    failures = []
    if episodeFrame.empty or "isPairedEmpiricalNonDominated" not in episodeFrame.columns:
        failures.append("eval_episode_logs.csv:missing_paired_non_dominance")
        return failures

    policiesBySeed = _expectedPoliciesBySeed(manifestFrame, config)
    keyColumns = ["scenarioId", "seed", "evalEpisodeId", "evalEnvSeed"]
    environmentColumns = ["scenarioId", "seed", "evalEpisodeId"]
    duplicateColumns = keyColumns + ["modelName"]
    _appendIf(episodeFrame.duplicated(duplicateColumns).any(), failures, "eval_episode_logs.csv:duplicate_paired_policy_keys")
    splitEnvironmentSeeds = (
        episodeFrame.groupby(environmentColumns, dropna=False)["evalEnvSeed"]
        .nunique(dropna=False)
    )
    _appendIf((splitEnvironmentSeeds != 1).any(), failures, "eval_episode_logs.csv:paired_group_env_seed_split")
    _appendIf(
        not np.isfinite(episodeFrame[OBJECTIVE_COLUMNS].to_numpy(dtype=float)).all(),
        failures,
        "eval_episode_logs.csv:nonfinite_objectives",
    )

    for groupValues, groupFrame in episodeFrame.groupby(keyColumns, dropna=False):
        groupSeed = int(groupValues[1])
        expectedPolicies = policiesBySeed.get(groupSeed, set(groupFrame["modelName"].astype(str)))
        actualPolicies = set(groupFrame["modelName"].astype(str))
        if actualPolicies != expectedPolicies:
            failures.append(f"paired_group:{groupValues}:policy_count_or_names")
        if groupFrame["evalEnvSeed"].nunique(dropna=False) != 1:
            failures.append(f"paired_group:{groupValues}:env_seed")
        if not bool(groupFrame["isPairedEmpiricalNonDominated"].eq(True).any()):
            failures.append(f"paired_group:{groupValues}:no_non_dominated_result")
    return failures[:50]


def _validateReportNRuns(runPaths):
    failures = []
    for fileName in REPORT_TABLES_REQUIRING_FIVE_RUNS:
        filePath = Path(runPaths["tablesDir"]) / fileName
        frame = _readCsv(filePath)
        if frame.empty or "n_runs" not in frame.columns:
            continue
        numericRuns = pd.to_numeric(frame["n_runs"], errors="coerce").dropna()
        if not numericRuns.empty and not bool((numericRuns == 5).all()):
            failures.append(f"{filePath}:n_runs_not_5")
    return failures


def _validateDissertationReportTables(runPaths):
    """Check the compact main-report tables and their trajectory source."""
    failures = []

    fixedPath = Path(runPaths["tablesDir"]) / "report_fixed_tradeoffs_main.csv"
    fixedFrame = _readCsv(fixedPath)
    if not fixedFrame.empty and {"regimeName", "scenarioId"}.issubset(fixedFrame.columns):
        expectedRegimes = {
            "balanced",
            "mild_cost",
            "strong_cost",
            "mild_nutrition",
            "strong_nutrition",
            "mild_waste",
            "strong_waste",
        }
        _appendIf(len(fixedFrame) != 7, failures, f"{fixedPath}:row_count")
        _appendIf(set(fixedFrame["regimeName"].astype(str)) != expectedRegimes, failures, f"{fixedPath}:regimes")

    comparatorPath = Path(runPaths["tablesDir"]) / "report_fixed_comparators_main.csv"
    comparatorFrame = _readCsv(comparatorPath)
    if not comparatorFrame.empty and "regimeName" in comparatorFrame.columns:
        expectedComparatorRegimes = {"balanced", "strong_cost", "strong_nutrition", "strong_waste"}
        _appendIf(len(comparatorFrame) != 4, failures, f"{comparatorPath}:row_count")
        _appendIf(
            set(comparatorFrame["regimeName"].astype(str)) != expectedComparatorRegimes,
            failures,
            f"{comparatorPath}:regimes",
        )

    shiftPath = Path(runPaths["tablesDir"]) / "report_shift_pc_main.csv"
    shiftFrame = _readCsv(shiftPath)
    expectedShiftIds = {
        "abrupt_balanced_to_strong_cost",
        "abrupt_balanced_to_strong_nutrition",
        "abrupt_balanced_to_strong_waste",
        "gradual_balanced_to_strong_cost",
        "gradual_balanced_to_strong_nutrition",
        "gradual_balanced_to_strong_waste",
    }
    if not shiftFrame.empty and "scenarioId" in shiftFrame.columns:
        _appendIf(len(shiftFrame) != 6, failures, f"{shiftPath}:row_count")
        _appendIf(set(shiftFrame["scenarioId"].astype(str)) != expectedShiftIds, failures, f"{shiftPath}:scenarios")

    recoveryPath = Path(runPaths["tablesDir"]) / "report_recovery_waste_sensitivity.csv"
    recoveryFrame = _readCsv(recoveryPath)
    if not recoveryFrame.empty and {"scenarioId", "targetRegime", "recovery_threshold"}.issubset(recoveryFrame.columns):
        _appendIf(len(recoveryFrame) != 6, failures, f"{recoveryPath}:row_count")
        _appendIf(set(recoveryFrame["targetRegime"].astype(str)) != {"strong_waste"}, failures, f"{recoveryPath}:target")
        thresholds = sorted(pd.to_numeric(recoveryFrame["recovery_threshold"], errors="coerce").dropna().unique())
        _appendIf(not np.allclose(thresholds, [0.85, 0.90, 0.95]), failures, f"{recoveryPath}:thresholds")
        _appendIf(
            set(recoveryFrame["scenarioId"].astype(str))
            != {"abrupt_balanced_to_strong_waste", "gradual_balanced_to_strong_waste"},
            failures,
            f"{recoveryPath}:scenarios",
        )

    complementarityPath = Path(runPaths["tablesDir"]) / "report_metric_complementarity.csv"
    complementarityFrame = _readCsv(complementarityPath)
    if not complementarityFrame.empty and "scenarioId" in complementarityFrame.columns:
        expectedCases = {
            "fixed_strong_nutrition",
            "abrupt_balanced_to_strong_cost",
            "abrupt_balanced_to_strong_waste",
            "gradual_balanced_to_strong_waste",
        }
        _appendIf(len(complementarityFrame) != 4, failures, f"{complementarityPath}:row_count")
        _appendIf(
            set(complementarityFrame["scenarioId"].astype(str)) != expectedCases,
            failures,
            f"{complementarityPath}:scenarios",
        )

    trajectoryPath = Path(runPaths["tablesDir"]) / "report_shift_trajectory_profile.csv"
    trajectoryFrame = _readCsv(trajectoryPath)
    if not trajectoryFrame.empty and {"scenarioId", "modelName", "step"}.issubset(trajectoryFrame.columns):
        _appendIf(
            set(trajectoryFrame["scenarioId"].astype(str)) != expectedShiftIds,
            failures,
            f"{trajectoryPath}:scenarios",
        )
        stepCounts = trajectoryFrame.groupby(["modelName", "scenarioId"], dropna=False)["step"].nunique()
        _appendIf(stepCounts.empty or (stepCounts != 21).any(), failures, f"{trajectoryPath}:steps_per_condition")

    return failures


def validateRunArtifacts(runPaths, config=None, resolvedConfig=None):
    """Check that a completed run contains the expected files and dimensions."""
    missingArtifacts = []

    for fileName in REQUIRED_LOG_FILES:
        filePath = Path(runPaths["logsDir"]) / fileName
        if not filePath.exists() or filePath.stat().st_size == 0:
            missingArtifacts.append(str(filePath))

    for fileName in REQUIRED_REPORT_TABLES:
        filePath = Path(runPaths["tablesDir"]) / fileName
        if not filePath.exists() or filePath.stat().st_size == 0:
            missingArtifacts.append(str(filePath))

    for fileName in REQUIRED_RESULTS_FILES:
        filePath = Path(runPaths["resultsDir"]) / fileName
        if not filePath.exists() or filePath.stat().st_size == 0:
            missingArtifacts.append(str(filePath))

    for fileName in REQUIRED_CHECKPOINT_FILES:
        filePath = Path(runPaths["checkpointsDir"]) / fileName
        if not filePath.exists() or filePath.stat().st_size == 0:
            missingArtifacts.append(str(filePath))

    for fileName in REQUIRED_REPORT_PLOTS:
        pngPath = Path(runPaths["plotsDir"]) / fileName
        pdfPath = pngPath.with_suffix(".pdf")
        for filePath in [pngPath, pdfPath]:
            if not filePath.exists() or filePath.stat().st_size == 0:
                missingArtifacts.append(str(filePath))

    missingArtifacts.extend(validateIntegrityManifest(runPaths))

    evalEpisodeFrame = _readCsv(Path(runPaths["logsDir"]) / "eval_episode_logs.csv")
    if "isPairedEmpiricalNonDominated" not in evalEpisodeFrame.columns:
        derivedEpisodePath = Path(runPaths["tablesDir"]) / "episode_summary.csv"
        derivedEpisodeFrame = _readCsv(derivedEpisodePath)
        if not derivedEpisodeFrame.empty:
            evalEpisodeFrame = derivedEpisodeFrame[derivedEpisodeFrame["phase"] == "eval"].copy()
    evalStepFrame = _readCsv(Path(runPaths["logsDir"]) / "eval_step_logs.csv")
    manifestFrame = _readCsv(Path(runPaths["checkpointsDir"]) / "model_manifest.csv")
    missingArtifacts.extend(_validateStoredConfig(runPaths, resolvedConfig))
    if config is not None:
        missingArtifacts.extend(_validateRunDimensions(runPaths, config, evalEpisodeFrame, evalStepFrame, manifestFrame))
        missingArtifacts.extend(_validatePairedNonDominance(config, evalEpisodeFrame, manifestFrame))
    missingArtifacts.extend(_validateReportNRuns(runPaths))
    missingArtifacts.extend(_validateDissertationReportTables(runPaths))

    shiftReportPath = Path(runPaths["tablesDir"]) / "report_shift_stability.csv"
    if shiftReportPath.exists() and shiftReportPath.stat().st_size > 0:
        shiftReport = pd.read_csv(shiftReportPath)
        for columnName in REQUIRED_SHIFT_STABILITY_COLUMNS:
            if columnName not in shiftReport.columns:
                missingArtifacts.append(f"{shiftReportPath}:{columnName}")
        for columnName in DISALLOWED_REPORT_COLUMNS:
            if columnName in shiftReport.columns:
                missingArtifacts.append(f"{shiftReportPath}:legacy:{columnName}")

    keyResultsPath = Path(runPaths["tablesDir"]) / "report_key_results.csv"
    if keyResultsPath.exists() and keyResultsPath.stat().st_size > 0:
        keyResults = pd.read_csv(keyResultsPath)
        for columnName in REQUIRED_KEY_RESULTS_COLUMNS:
            if columnName not in keyResults.columns:
                missingArtifacts.append(f"{keyResultsPath}:{columnName}")
        for columnName in DISALLOWED_REPORT_COLUMNS:
            if columnName in keyResults.columns:
                missingArtifacts.append(f"{keyResultsPath}:legacy:{columnName}")

    return missingArtifacts
