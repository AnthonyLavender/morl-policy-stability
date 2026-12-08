import numpy as np
import pandas as pd


SLOT_ORDER = ["breakfast", "lunch", "dinner"]
OBJECTIVE_COLUMNS = ["rCost", "rNutrition", "rWaste"]
WEIGHT_COLUMNS = ["wCost", "wNutrition", "wWaste"]
SHIFT_SCENARIOS = ["abrupt", "gradual"]


def _distributionFromActions(actions, nActions):
    if len(actions) == 0:
        return np.zeros(nActions, dtype=float)
    counts = np.bincount(np.asarray(actions, dtype=int), minlength=nActions).astype(float)
    return counts / max(1.0, counts.sum())


def _distributionFromLabels(labels, allLabels):
    labels = list(labels)
    if len(labels) == 0:
        return np.zeros(len(allLabels), dtype=float)
    counts = np.asarray([labels.count(label) for label in allLabels], dtype=float)
    return counts / max(1.0, counts.sum())


def _l1Distance(beforeDistribution, afterDistribution):
    return float(np.abs(beforeDistribution - afterDistribution).sum())


def _actionDistributionDriftL1(actionsBefore, actionsAfter, nActions):
    beforeDistribution = _distributionFromActions(actionsBefore, nActions)
    afterDistribution = _distributionFromActions(actionsAfter, nActions)
    return _l1Distance(beforeDistribution, afterDistribution)


def _categoryDriftL1(categoriesBefore, categoriesAfter):
    allCategories = sorted(set(categoriesBefore).union(set(categoriesAfter)))
    beforeDistribution = _distributionFromLabels(categoriesBefore, allCategories)
    afterDistribution = _distributionFromLabels(categoriesAfter, allCategories)
    return _l1Distance(beforeDistribution, afterDistribution)


def _slotDistributionDrift(frameBefore, frameAfter, valueColumn, nActions=None):
    driftValues = []
    allLabels = sorted(set(frameBefore[valueColumn].astype(str)).union(set(frameAfter[valueColumn].astype(str))))
    for slotName in SLOT_ORDER:
        beforeValues = frameBefore[frameBefore["slot"] == slotName][valueColumn]
        afterValues = frameAfter[frameAfter["slot"] == slotName][valueColumn]
        if valueColumn == "selectedAction":
            driftValues.append(
                _l1Distance(
                    _distributionFromActions(beforeValues.to_numpy(dtype=int), int(nActions)),
                    _distributionFromActions(afterValues.to_numpy(dtype=int), int(nActions)),
                )
            )
        else:
            driftValues.append(
                _l1Distance(
                    _distributionFromLabels(beforeValues.astype(str).to_list(), allLabels),
                    _distributionFromLabels(afterValues.astype(str).to_list(), allLabels),
                )
            )
    return float(np.mean(driftValues)) if driftValues else np.nan


def _sameSlotSwitchRate(groupFrame):
    """Compare choices only with the previous comparable breakfast/lunch/dinner slot."""
    switchValues = []
    for _, slotFrame in groupFrame.sort_values("step").groupby("slot", dropna=False):
        actions = slotFrame["selectedAction"].to_numpy(dtype=int)
        if len(actions) > 1:
            switchValues.extend((actions[1:] != actions[:-1]).astype(float).tolist())
    return float(np.mean(switchValues)) if switchValues else 0.0


def _vectorRewards(frame):
    return frame[OBJECTIVE_COLUMNS].to_numpy(dtype=float)


def _targetWeightsForShift(groupFrame, shiftStep, shiftEndStep, scenarioName):
    if scenarioName == "gradual" and shiftEndStep >= 0:
        targetFrame = groupFrame[groupFrame["step"] >= shiftEndStep]
    else:
        targetFrame = groupFrame[groupFrame["step"] >= shiftStep]
    if targetFrame.empty:
        targetFrame = groupFrame[groupFrame["step"] >= shiftStep]
    if targetFrame.empty:
        return np.asarray([np.nan, np.nan, np.nan], dtype=float)
    firstTargetRow = targetFrame.sort_values("step").iloc[0]
    return firstTargetRow[WEIGHT_COLUMNS].to_numpy(dtype=float)


def _preShiftFrame(groupFrame, shiftStep):
    return groupFrame[groupFrame["step"] < shiftStep]


# Gradual boundaries are deliberate: source 0-7, transition 8-13, target 14-20
# for the locked final configuration (shiftStep=7, shiftEndStep=14).
def _sourceFrame(groupFrame, shiftStep, shiftEndStep, scenarioName):
    if scenarioName == "gradual" and shiftEndStep > shiftStep:
        return groupFrame[groupFrame["step"] <= shiftStep]
    return _preShiftFrame(groupFrame, shiftStep)


def _targetActiveFrame(groupFrame, shiftStep, shiftEndStep, scenarioName):
    if scenarioName == "shock" and shiftEndStep > shiftStep:
        return groupFrame[(groupFrame["step"] >= shiftStep) & (groupFrame["step"] < shiftEndStep)]
    if scenarioName == "gradual" and shiftEndStep > shiftStep:
        return groupFrame[groupFrame["step"] >= shiftEndStep]
    return groupFrame[groupFrame["step"] >= shiftStep]


def _transitionFrame(groupFrame, shiftStep, shiftEndStep, scenarioName):
    if scenarioName != "gradual" or shiftEndStep <= shiftStep:
        return groupFrame.iloc[0:0].copy()
    return groupFrame[(groupFrame["step"] > shiftStep) & (groupFrame["step"] < shiftEndStep)]


def _targetWeightedRewards(frame, targetWeights):
    if frame.empty:
        return np.asarray([], dtype=float)
    return _vectorRewards(frame) @ np.asarray(targetWeights, dtype=float)


def addTargetRescoredReward(stepFrame):
    """Add one common final-target utility to every step of each evaluation scenario.

    Shift scenarios are rescored with the final target vector across the full episode.
    Fixed scenarios use their fixed active vector, so the rescored reward should match
    the contemporaneous scalar reward subject to floating-point tolerance.
    """
    if stepFrame.empty:
        return stepFrame.copy()

    frame = _ensureStepMetadata(stepFrame)
    frame["targetWCost"] = np.nan
    frame["targetWNutrition"] = np.nan
    frame["targetWWaste"] = np.nan

    scenarioColumns = [
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
    ]
    for _, scenarioFrame in frame.groupby(scenarioColumns, dropna=False):
        scenarioName = str(scenarioFrame["scenarioName"].iloc[0])
        shiftStepValue = scenarioFrame["shiftStep"].iloc[0]
        shiftEndValue = scenarioFrame["shiftEndStep"].iloc[0]
        shiftStep = int(shiftStepValue) if not pd.isna(shiftStepValue) else -1
        shiftEndStep = int(shiftEndValue) if not pd.isna(shiftEndValue) else -1

        if shiftStep >= 0:
            targetWeights = _targetWeightsForShift(
                scenarioFrame,
                shiftStep,
                shiftEndStep,
                scenarioName,
            )
        else:
            firstRow = scenarioFrame.sort_values("step").iloc[0]
            targetWeights = firstRow[WEIGHT_COLUMNS].to_numpy(dtype=float)

        frame.loc[scenarioFrame.index, ["targetWCost", "targetWNutrition", "targetWWaste"]] = targetWeights

    targetWeightMatrix = frame[["targetWCost", "targetWNutrition", "targetWWaste"]].to_numpy(dtype=float)
    frame["targetRescoredReward"] = np.sum(_vectorRewards(frame) * targetWeightMatrix, axis=1)
    return frame


def makeShiftTrajectoryProfile(stepFrame):
    """Create seed-first full-episode trajectories for abrupt and gradual shifts.

    Thirty evaluation episodes are averaged within each training seed at every step.
    The final report mean and standard deviation are then calculated across seed-level
    trajectories, preserving the training seed as the statistical unit.
    """
    if stepFrame.empty:
        return pd.DataFrame()

    frame = addTargetRescoredReward(stepFrame)
    frame = frame[frame["scenarioName"].isin(SHIFT_SCENARIOS)].copy()
    if frame.empty:
        return pd.DataFrame()

    seedGroupColumns = [
        "phase",
        "modelName",
        "modelType",
        "seed",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
        "step",
        "targetWCost",
        "targetWNutrition",
        "targetWWaste",
    ]
    seedMetricColumns = [
        "targetRescoredReward",
        "scalarReward",
        "rCost",
        "rNutrition",
        "rWaste",
    ]
    seedFrame = (
        frame.groupby(seedGroupColumns, dropna=False)[seedMetricColumns]
        .mean(numeric_only=True)
        .reset_index()
        .rename(
            columns={
                "rCost": "costReward",
                "rNutrition": "nutritionReward",
                "rWaste": "wasteReward",
            }
        )
    )

    summaryColumns = [column for column in seedGroupColumns if column != "seed"]
    metricColumns = [
        "targetRescoredReward",
        "scalarReward",
        "costReward",
        "nutritionReward",
        "wasteReward",
    ]
    summaryFrame = (
        seedFrame.groupby(summaryColumns, dropna=False)[metricColumns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summaryFrame.columns = [
        "_".join([part for part in column if part]) if isinstance(column, tuple) else column
        for column in summaryFrame.columns
    ]
    nRunsFrame = (
        seedFrame.groupby(summaryColumns, dropna=False)["seed"]
        .nunique()
        .reset_index(name="n_runs")
    )
    return summaryFrame.merge(nRunsFrame, on=summaryColumns, how="left")


def _recoveryTimeFromSeries(stepValues, rewardValues, recoveryWindow, recoveryThreshold, referenceReward=None):
    """Find the first post-target step whose rolling target-weighted reward recovers."""
    if len(stepValues) == 0:
        return np.nan

    rewardSeries = pd.Series(rewardValues, dtype=float)
    if referenceReward is None or pd.isna(referenceReward):
        referenceReward = float(rewardSeries.tail(recoveryWindow).mean())
    thresholdValue = float(recoveryThreshold) * float(referenceReward)
    rollingReward = rewardSeries.rolling(int(recoveryWindow), min_periods=1).mean()

    firstStep = int(stepValues[0])
    for stepValue, rewardValue in zip(stepValues, rollingReward):
        if rewardValue >= thresholdValue:
            return int(stepValue - firstStep)
    return np.nan


def _recoveryMetricsFromTargetRewards(
    beforeTargetRewards,
    afterTargetSteps,
    afterTargetRewards,
    recoveryWindow,
    recoveryThreshold,
):
    preMean = float(np.mean(beforeTargetRewards)) if len(beforeTargetRewards) else np.nan
    firstPostRewards = afterTargetRewards[: int(recoveryWindow)]
    postImmediateMean = float(np.mean(firstPostRewards)) if len(firstPostRewards) else np.nan
    immediateChange = (
        postImmediateMean - preMean
        if not pd.isna(preMean) and not pd.isna(postImmediateMean)
        else np.nan
    )
    initialDeficit = max(0.0, preMean - postImmediateMean) if not pd.isna(immediateChange) else np.nan
    initialDeficitPresent = bool(initialDeficit > 1e-12) if not pd.isna(initialDeficit) else False
    thresholdValue = float(recoveryThreshold) * preMean if not pd.isna(preMean) else np.nan
    if len(afterTargetRewards):
        rollingRewards = (
            pd.Series(afterTargetRewards, dtype=float)
            .rolling(int(recoveryWindow), min_periods=1)
            .mean()
            .to_numpy(dtype=float)
        )
    else:
        rollingRewards = np.asarray([], dtype=float)
    # Recovery time is only meaningful when the initial target-active performance
    # is below the chosen fraction of the pre-shift reference level.
    recoveryRequired = (
        bool(postImmediateMean < thresholdValue)
        if not pd.isna(postImmediateMean) and not pd.isna(thresholdValue)
        else False
    )
    # Use the same rolling target-weighted series for both recovery and deficit area.
    deficitArea = (
        float(np.maximum(0.0, thresholdValue - rollingRewards).sum())
        if not pd.isna(thresholdValue) and len(rollingRewards)
        else np.nan
    )
    recoveryTime = _recoveryTimeFromSeries(
        afterTargetSteps,
        afterTargetRewards,
        recoveryWindow,
        recoveryThreshold,
        referenceReward=preMean,
    )
    recoveryObserved = bool(recoveryRequired and not pd.isna(recoveryTime))
    recoveryTimeWhenRequired = recoveryTime if recoveryRequired and recoveryObserved else np.nan

    return {
        "targetWeightedRewardBeforeShift": preMean,
        "targetWeightedRewardAfterShift": postImmediateMean,
        "targetWeightedImmediateChange": immediateChange,
        "targetWeightedRewardDropDiagnostic": -immediateChange if not pd.isna(immediateChange) else np.nan,
        "initialDeficitPresent": initialDeficitPresent,
        "recoveryRequired": recoveryRequired,
        "recoveryObserved": recoveryObserved,
        "recoveryTimeWhenRequired": recoveryTimeWhenRequired,
        "targetWeightedRecoveryTimeDiagnostic": recoveryTime,
        "initialPerformanceDeficit": initialDeficit,
        "targetWeightedDeficitArea": deficitArea,
    }


def _ensureStepMetadata(frame):
    frame = frame.copy()
    for column in ["scenarioName", "scenarioType", "sourceRegime", "regimeName", "targetRegime"]:
        if column not in frame.columns:
            frame[column] = "none"
    if "scenarioId" not in frame.columns:
        frame["scenarioId"] = frame["scenarioName"]
    if "evalEpisodeId" not in frame.columns:
        frame["evalEpisodeId"] = frame["episode"]
    if "evalEnvSeed" not in frame.columns:
        frame["evalEnvSeed"] = np.nan
    if "shiftStep" not in frame.columns:
        frame["shiftStep"] = -1
    if "shiftEndStep" not in frame.columns:
        frame["shiftEndStep"] = -1
    for column in WEIGHT_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame


def summariseStepLogs(stepFrame, recoveryWindow=3, recoveryThreshold=0.90):
    """Turn raw step logs into episode-level performance and stability metrics."""
    if stepFrame.empty:
        return pd.DataFrame()

    frame = _ensureStepMetadata(stepFrame)

    groupColumns = [
        "runId",
        "phase",
        "modelName",
        "modelType",
        "seed",
        "episode",
        "evalEpisodeId",
        "evalEnvSeed",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
    ]

    rows = []
    nActions = int(frame["selectedAction"].max()) + 1 if "selectedAction" in frame.columns else 1
    for groupValues, groupFrame in frame.groupby(groupColumns, dropna=False):
        groupFrame = groupFrame.sort_values("step")
        row = dict(zip(groupColumns, groupValues))
        scalarRewards = groupFrame["scalarReward"].to_numpy(dtype=float)
        actions = groupFrame["selectedAction"].to_numpy(dtype=int)

        row.update(
            {
                "steps": int(len(groupFrame)),
                "totalScalarReward": float(np.sum(scalarRewards)),
                "avgScalarReward": float(np.mean(scalarRewards)),
                "totalCostReward": float(groupFrame["rCost"].sum()),
                "avgCostReward": float(groupFrame["rCost"].mean()),
                "totalNutritionReward": float(groupFrame["rNutrition"].sum()),
                "avgNutritionReward": float(groupFrame["rNutrition"].mean()),
                "totalWasteReward": float(groupFrame["rWaste"].sum()),
                "avgWasteReward": float(groupFrame["rWaste"].mean()),
                "validActionRate": float(groupFrame["isValidAction"].mean()),
                "mealSlotConsistency": float((groupFrame["slot"] == groupFrame["mealType"]).mean()),
                "uniqueActionCount": int(groupFrame["selectedAction"].nunique()),
                "uniqueCategoryCount": int(groupFrame["category"].nunique()),
                "repetitionRate": float(1.0 - groupFrame["selectedAction"].nunique() / max(1, len(groupFrame))),
                "sameSlotSwitchRate": _sameSlotSwitchRate(groupFrame),
            }
        )

        if len(actions) > 1:
            row["actionSwitchRateDiagnostic"] = float(np.mean(actions[1:] != actions[:-1]))
        else:
            row["actionSwitchRateDiagnostic"] = 0.0

        shiftStep = int(row["shiftStep"]) if not pd.isna(row["shiftStep"]) else -1
        shiftEndStep = int(row["shiftEndStep"]) if not pd.isna(row["shiftEndStep"]) else -1
        if shiftStep >= 0:
            beforeFrame = _sourceFrame(groupFrame, shiftStep, shiftEndStep, row["scenarioName"])
            afterFrame = _targetActiveFrame(groupFrame, shiftStep, shiftEndStep, row["scenarioName"])
            firstPostFrame = afterFrame.head(int(recoveryWindow))
            row["beforeShiftAvgRewardDiagnostic"] = float(beforeFrame["scalarReward"].mean()) if not beforeFrame.empty else np.nan
            row["afterShiftAvgRewardDiagnostic"] = float(firstPostFrame["scalarReward"].mean()) if not firstPostFrame.empty else np.nan
            row["rewardDropAfterShiftDiagnostic"] = (
                row["beforeShiftAvgRewardDiagnostic"] - row["afterShiftAvgRewardDiagnostic"]
                if not beforeFrame.empty and not firstPostFrame.empty
                else np.nan
            )
            targetWeights = _targetWeightsForShift(groupFrame, shiftStep, shiftEndStep, row["scenarioName"])
            beforeTargetRewards = _targetWeightedRewards(beforeFrame, targetWeights)
            afterTargetRewards = _targetWeightedRewards(afterFrame, targetWeights)
            row["targetWCost"] = float(targetWeights[0])
            row["targetWNutrition"] = float(targetWeights[1])
            row["targetWWaste"] = float(targetWeights[2])
            row.update(
                _recoveryMetricsFromTargetRewards(
                    beforeTargetRewards,
                    afterFrame["step"].to_numpy(dtype=int),
                    afterTargetRewards,
                    recoveryWindow,
                    recoveryThreshold,
                )
            )
            row["episodeActionDistributionDriftL1Diagnostic"] = _actionDistributionDriftL1(
                beforeFrame["selectedAction"].to_numpy(dtype=int),
                afterFrame["selectedAction"].to_numpy(dtype=int),
                nActions,
            )
            row["episodeCategoryDriftL1Diagnostic"] = _categoryDriftL1(
                beforeFrame["category"].astype(str).to_list(),
                afterFrame["category"].astype(str).to_list(),
            )
        else:
            row["beforeShiftAvgRewardDiagnostic"] = np.nan
            row["afterShiftAvgRewardDiagnostic"] = np.nan
            row["rewardDropAfterShiftDiagnostic"] = np.nan
            row["targetWCost"] = np.nan
            row["targetWNutrition"] = np.nan
            row["targetWWaste"] = np.nan
            row["targetWeightedRewardBeforeShift"] = np.nan
            row["targetWeightedRewardAfterShift"] = np.nan
            row["targetWeightedImmediateChange"] = np.nan
            row["targetWeightedRewardDropDiagnostic"] = np.nan
            row["initialDeficitPresent"] = False
            row["recoveryRequired"] = False
            row["recoveryObserved"] = False
            row["recoveryTimeWhenRequired"] = np.nan
            row["targetWeightedRecoveryTimeDiagnostic"] = np.nan
            row["initialPerformanceDeficit"] = np.nan
            row["targetWeightedDeficitArea"] = np.nan
            row["episodeActionDistributionDriftL1Diagnostic"] = np.nan
            row["episodeCategoryDriftL1Diagnostic"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def summariseAcrossSeeds(episodeFrame):
    """Average episode metrics across seeds for final tables.

    n_runs is the number of distinct configured seeds contributing to each row.
    """
    if episodeFrame.empty:
        return pd.DataFrame()

    episodeFrame = episodeFrame.copy()
    for column, defaultValue in [
        ("evalEpisodeId", -1),
        ("evalEnvSeed", np.nan),
        ("scenarioId", "none"),
        ("scenarioName", "none"),
        ("scenarioType", "none"),
        ("sourceRegime", "none"),
        ("regimeName", "none"),
        ("targetRegime", "none"),
        ("shiftStep", -1),
        ("shiftEndStep", -1),
    ]:
        if column not in episodeFrame.columns:
            episodeFrame[column] = defaultValue

    metricColumns = [
        column
        for column in episodeFrame.columns
        if column
        not in {
            "runId",
            "phase",
            "modelName",
            "modelType",
            "seed",
            "episode",
            "evalEpisodeId",
            "evalEnvSeed",
            "scenarioId",
            "scenarioName",
            "scenarioType",
            "sourceRegime",
            "regimeName",
            "targetRegime",
            "shiftStep",
            "shiftEndStep",
            "isPairedEmpiricalNonDominated",
        }
        and pd.api.types.is_numeric_dtype(episodeFrame[column])
    ]
    groupColumns = [
        "phase",
        "modelName",
        "modelType",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
    ]
    summaryFrame = (
        episodeFrame.groupby(groupColumns, dropna=False)[metricColumns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summaryFrame.columns = [
        "_".join([part for part in column if part]) if isinstance(column, tuple) else column
        for column in summaryFrame.columns
    ]
    nRunsFrame = (
        episodeFrame.groupby(groupColumns, dropna=False)["seed"]
        .nunique()
        .reset_index(name="n_runs")
    )
    summaryFrame = summaryFrame.merge(nRunsFrame, on=groupColumns, how="left")
    return summaryFrame


def addRollingRewards(stepFrame, windowSize=5):
    if stepFrame.empty:
        return stepFrame
    frame = stepFrame.sort_values(["modelName", "seed", "episode", "step"]).copy()
    if "scenarioId" not in frame.columns:
        frame["scenarioId"] = frame.get("scenarioName", "none")
    groupColumns = ["modelName", "seed", "episode", "scenarioId"]
    frame["rollingScalarReward"] = (
        frame.groupby(groupColumns, dropna=False)["scalarReward"]
        .rolling(windowSize, min_periods=1)
        .mean()
        .reset_index(level=groupColumns, drop=True)
    )
    return frame


def makeRecoverySensitivity(stepFrame, thresholds, recoveryWindow=3):
    """Recompute target-weighted recovery metrics over multiple thresholds."""
    if stepFrame.empty:
        return pd.DataFrame()

    frame = _ensureStepMetadata(stepFrame)

    groupColumns = [
        "runId",
        "phase",
        "modelName",
        "modelType",
        "seed",
        "episode",
        "evalEpisodeId",
        "evalEnvSeed",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
    ]
    rows = []
    for groupValues, groupFrame in frame.groupby(groupColumns, dropna=False):
        groupRow = dict(zip(groupColumns, groupValues))
        shiftStep = int(groupRow["shiftStep"]) if not pd.isna(groupRow["shiftStep"]) else -1
        shiftEndStep = int(groupRow["shiftEndStep"]) if not pd.isna(groupRow["shiftEndStep"]) else -1
        if shiftStep < 0:
            continue
        groupFrame = groupFrame.sort_values("step")
        beforeFrame = _sourceFrame(groupFrame, shiftStep, shiftEndStep, groupRow["scenarioName"])
        afterFrame = _targetActiveFrame(groupFrame, shiftStep, shiftEndStep, groupRow["scenarioName"])
        targetWeights = _targetWeightsForShift(groupFrame, shiftStep, shiftEndStep, groupRow["scenarioName"])
        beforeTargetRewards = _targetWeightedRewards(beforeFrame, targetWeights)
        afterTargetRewards = _targetWeightedRewards(afterFrame, targetWeights)
        for threshold in thresholds:
            sensitivityRow = dict(groupRow)
            sensitivityRow["recovery_threshold"] = float(threshold)
            sensitivityRow.update(
                _recoveryMetricsFromTargetRewards(
                    beforeTargetRewards,
                    afterFrame["step"].to_numpy(dtype=int),
                    afterTargetRewards,
                    int(recoveryWindow),
                    float(threshold),
                )
            )
            rows.append(sensitivityRow)
    detailFrame = pd.DataFrame(rows)
    if detailFrame.empty:
        return detailFrame

    summaryColumns = [
        "phase",
        "modelName",
        "modelType",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
        "recovery_threshold",
    ]
    seedColumns = summaryColumns + ["seed"]
    metricColumns = [
        "recoveryRequired",
        "recoveryObserved",
        "initialDeficitPresent",
        "recoveryTimeWhenRequired",
        "initialPerformanceDeficit",
        "targetWeightedDeficitArea",
        "targetWeightedImmediateChange",
    ]
    seedFrame = (
        detailFrame.groupby(seedColumns, dropna=False)[metricColumns]
        .mean(numeric_only=True)
        .reset_index()
    )
    summaryFrame = (
        seedFrame.groupby(summaryColumns, dropna=False)[metricColumns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summaryFrame.columns = [
        "_".join([part for part in column if part]) if isinstance(column, tuple) else column
        for column in summaryFrame.columns
    ]
    summaryFrame = summaryFrame.rename(
        columns={
            "recoveryRequired_mean": "recoveryRequiredShare_mean",
            "recoveryRequired_std": "recoveryRequiredShare_std",
            "recoveryObserved_mean": "recoveryObservedShare_mean",
            "recoveryObserved_std": "recoveryObservedShare_std",
            "initialDeficitPresent_mean": "initialDeficitPresentShare_mean",
            "initialDeficitPresent_std": "initialDeficitPresentShare_std",
        }
    )
    episodeCountFrame = (
        detailFrame.groupby(summaryColumns, dropna=False)
        .size()
        .reset_index(name="episode_count")
    )
    nRunsFrame = (
        seedFrame.groupby(summaryColumns, dropna=False)["seed"]
        .nunique()
        .reset_index(name="n_runs")
    )
    return summaryFrame.merge(episodeCountFrame, on=summaryColumns, how="left").merge(
        nRunsFrame, on=summaryColumns, how="left"
    )


def makeShiftDriftFrame(stepFrame):
    """Pool evaluation episodes within each seed before computing slot-level drift."""
    if stepFrame.empty:
        return pd.DataFrame()

    frame = _ensureStepMetadata(stepFrame)
    nActions = int(frame["selectedAction"].max()) + 1 if "selectedAction" in frame.columns else 1
    groupColumns = [
        "phase",
        "modelName",
        "modelType",
        "seed",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
    ]
    fixedGroups = {
        (rowKey[1], rowKey[3], rowKey[7]): groupFrame.sort_values("step")
        for rowKey, groupFrame in frame[frame["scenarioName"] == "fixed"].groupby(groupColumns, dropna=False)
        if rowKey[4] == f"fixed_{rowKey[7]}"
    }

    rows = []
    shiftFrame = frame[frame["scenarioName"].isin(SHIFT_SCENARIOS)].copy()
    for groupValues, groupFrame in shiftFrame.groupby(groupColumns, dropna=False):
        groupFrame = groupFrame.sort_values("step")
        row = dict(zip(groupColumns, groupValues))
        shiftStep = int(row["shiftStep"]) if not pd.isna(row["shiftStep"]) else -1
        shiftEndStep = int(row["shiftEndStep"]) if not pd.isna(row["shiftEndStep"]) else -1
        beforeFrame = _sourceFrame(groupFrame, shiftStep, shiftEndStep, row["scenarioName"])
        afterFrame = _targetActiveFrame(groupFrame, shiftStep, shiftEndStep, row["scenarioName"])
        row["pooledEpisodeCount"] = int(groupFrame["evalEpisodeId"].nunique())
        row["preTargetActionCount"] = int(len(beforeFrame))
        row["postTargetActionCount"] = int(len(afterFrame))
        row["slotActionDriftL1"] = _slotDistributionDrift(beforeFrame, afterFrame, "selectedAction", nActions=nActions)
        row["categoryDriftL1"] = _slotDistributionDrift(beforeFrame, afterFrame, "category")

        fixedKey = (row["modelName"], row["seed"], row["sourceRegime"])
        fixedFrame = fixedGroups.get(fixedKey, pd.DataFrame())
        if not fixedFrame.empty:
            fixedBeforeFrame = _sourceFrame(fixedFrame, shiftStep, shiftEndStep, row["scenarioName"])
            fixedAfterFrame = _targetActiveFrame(fixedFrame, shiftStep, shiftEndStep, row["scenarioName"])
            row["fixedBalancedTemporalSlotActionDriftL1"] = _slotDistributionDrift(
                fixedBeforeFrame,
                fixedAfterFrame,
                "selectedAction",
                nActions=nActions,
            )
            row["fixedBalancedTemporalCategoryDriftL1"] = _slotDistributionDrift(
                fixedBeforeFrame,
                fixedAfterFrame,
                "category",
            )
        else:
            row["fixedBalancedTemporalSlotActionDriftL1"] = np.nan
            row["fixedBalancedTemporalCategoryDriftL1"] = np.nan
        row["slotActionDriftExcessOverFixedTemporal"] = (
            row["slotActionDriftL1"] - row["fixedBalancedTemporalSlotActionDriftL1"]
            if not pd.isna(row["fixedBalancedTemporalSlotActionDriftL1"])
            else np.nan
        )
        row["categoryDriftExcessOverFixedTemporal"] = (
            row["categoryDriftL1"] - row["fixedBalancedTemporalCategoryDriftL1"]
            if not pd.isna(row["fixedBalancedTemporalCategoryDriftL1"])
            else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows)


def makePostTargetSpecialistGapFrame(stepFrame):
    """Compare each shifted policy with the matched fixed specialist in target-active steps."""
    if stepFrame.empty:
        return pd.DataFrame()

    frame = _ensureStepMetadata(stepFrame)
    groupColumns = [
        "phase",
        "modelName",
        "modelType",
        "seed",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
    ]
    rows = []
    shiftFrame = frame[frame["scenarioName"].isin(SHIFT_SCENARIOS)].copy()
    for groupValues, groupFrame in shiftFrame.groupby(groupColumns, dropna=False):
        groupFrame = groupFrame.sort_values("step")
        row = dict(zip(groupColumns, groupValues))
        shiftStep = int(row["shiftStep"]) if not pd.isna(row["shiftStep"]) else -1
        shiftEndStep = int(row["shiftEndStep"]) if not pd.isna(row["shiftEndStep"]) else -1
        targetWeights = _targetWeightsForShift(groupFrame, shiftStep, shiftEndStep, row["scenarioName"])
        afterFrame = _targetActiveFrame(groupFrame, shiftStep, shiftEndStep, row["scenarioName"])
        row["testedPostTargetMeanReward"] = (
            float(np.mean(_targetWeightedRewards(afterFrame, targetWeights))) if not afterFrame.empty else np.nan
        )
        row["postTargetStepCount"] = int(len(afterFrame))
        row["postTargetEpisodeCount"] = int(afterFrame["evalEpisodeId"].nunique()) if not afterFrame.empty else 0
        row["specialistModelName"] = f"fixed_{row['targetRegime']}"
        rows.append(row)

    targetFrame = pd.DataFrame(rows)
    if targetFrame.empty:
        return targetFrame

    specialistFrame = targetFrame[
        targetFrame["modelName"] == targetFrame["specialistModelName"]
    ][
        [
            "seed",
            "scenarioId",
            "specialistModelName",
            "testedPostTargetMeanReward",
        ]
    ].rename(columns={"testedPostTargetMeanReward": "specialistPostTargetMeanReward"})
    mergedFrame = targetFrame.merge(
        specialistFrame,
        on=["seed", "scenarioId", "specialistModelName"],
        how="left",
    )
    mergedFrame["postTargetSpecialistGapMean"] = (
        mergedFrame["specialistPostTargetMeanReward"] - mergedFrame["testedPostTargetMeanReward"]
    )
    return mergedFrame


def makeGradualTransitionProfile(stepFrame):
    """Summarise partially transitioned gradual steps after episode pooling within seed."""
    if stepFrame.empty:
        return pd.DataFrame()

    frame = _ensureStepMetadata(stepFrame)
    gradualFrame = frame[frame["scenarioName"] == "gradual"].copy()
    if gradualFrame.empty:
        return pd.DataFrame()

    groupColumns = [
        "phase",
        "modelName",
        "modelType",
        "seed",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
    ]
    transitionRows = []
    for groupValues, groupFrame in gradualFrame.groupby(groupColumns, dropna=False):
        groupFrame = groupFrame.sort_values("step")
        rowBase = dict(zip(groupColumns, groupValues))
        shiftStep = int(rowBase["shiftStep"]) if not pd.isna(rowBase["shiftStep"]) else -1
        shiftEndStep = int(rowBase["shiftEndStep"]) if not pd.isna(rowBase["shiftEndStep"]) else -1
        transitionFrame = _transitionFrame(groupFrame, shiftStep, shiftEndStep, rowBase["scenarioName"])
        if transitionFrame.empty:
            continue
        targetWeights = _targetWeightsForShift(groupFrame, shiftStep, shiftEndStep, rowBase["scenarioName"])
        transitionFrame = transitionFrame.copy()
        transitionFrame["targetRescoredReward"] = _targetWeightedRewards(transitionFrame, targetWeights)
        transitionFrame["transitionProgress"] = (
            (transitionFrame["step"] - shiftStep) / max(1, shiftEndStep - shiftStep)
        )
        for stepValue, stepFrameForSeed in transitionFrame.groupby("step", dropna=False):
            transitionRow = dict(rowBase)
            transitionRow["step"] = int(stepValue)
            transitionRow["transitionProgress"] = float(stepFrameForSeed["transitionProgress"].mean())
            transitionRow["transitionEpisodeCount"] = int(stepFrameForSeed["evalEpisodeId"].nunique())
            transitionRow["transitionScalarReward"] = float(stepFrameForSeed["scalarReward"].mean())
            transitionRow["transitionScalarRewardEpisodeStd"] = float(stepFrameForSeed["scalarReward"].std(ddof=1))
            transitionRow["transitionCostReward"] = float(stepFrameForSeed["rCost"].mean())
            transitionRow["transitionNutritionReward"] = float(stepFrameForSeed["rNutrition"].mean())
            transitionRow["transitionWasteReward"] = float(stepFrameForSeed["rWaste"].mean())
            transitionRow["transitionTargetRescoredReward"] = float(stepFrameForSeed["targetRescoredReward"].mean())
            transitionRow["transitionTargetRescoredRewardEpisodeStd"] = float(
                stepFrameForSeed["targetRescoredReward"].std(ddof=1)
            )
            transitionRows.append(transitionRow)

    seedFrame = pd.DataFrame(transitionRows)
    if seedFrame.empty:
        return seedFrame

    summaryColumns = [
        "phase",
        "modelName",
        "modelType",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
        "step",
        "transitionProgress",
    ]
    metricColumns = [
        "transitionScalarReward",
        "transitionScalarRewardEpisodeStd",
        "transitionCostReward",
        "transitionNutritionReward",
        "transitionWasteReward",
        "transitionTargetRescoredReward",
        "transitionTargetRescoredRewardEpisodeStd",
        "transitionEpisodeCount",
    ]
    summaryFrame = (
        seedFrame.groupby(summaryColumns, dropna=False)[metricColumns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summaryFrame.columns = [
        "_".join([part for part in column if part]) if isinstance(column, tuple) else column
        for column in summaryFrame.columns
    ]
    nRunsFrame = (
        seedFrame.groupby(summaryColumns, dropna=False)["seed"]
        .nunique()
        .reset_index(name="n_runs")
    )
    return summaryFrame.merge(nRunsFrame, on=summaryColumns, how="left")
