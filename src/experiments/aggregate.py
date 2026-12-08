import pandas as pd

from src.metrics.metrics import (
    makeGradualTransitionProfile,
    makePostTargetSpecialistGapFrame,
    makeRecoverySensitivity,
    makeShiftDriftFrame,
    makeShiftTrajectoryProfile,
    summariseAcrossSeeds,
    summariseStepLogs,
)
from src.metrics.pareto import addPairedEmpiricalNonDominanceColumns
from src.utils.logging import readCsvIfExists, writeRowsCsv
from src.utils.reporting import (
    FIXED_REGIME_ORDER,
    SHIFT_SCENARIO_ORDER,
    formatMarkdownValue,
    formatMeanStd,
    labelModel,
    labelRegime,
    labelScenario,
    makeModelLabelTable,
    orderIndex,
)


SHIFT_SCENARIOS = ["abrupt", "gradual"]


def _writeFrame(outputPath, frame):
    writeRowsCsv(outputPath, frame.to_dict("records"))


def _writeMarkdown(outputPath, frame):
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        outputPath.write_text("", encoding="utf-8")
        return

    markdownLines = []
    columns = list(frame.columns)
    markdownLines.append("| " + " | ".join(columns) + " |")
    markdownLines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in frame.iterrows():
        markdownLines.append("| " + " | ".join(formatMarkdownValue(row[column]) for column in columns) + " |")
    outputPath.write_text("\n".join(markdownLines) + "\n", encoding="utf-8")


def _formatMeanStdColumns(summaryFrame, metricNames):
    for metricName in metricNames:
        meanColumn = f"{metricName}_mean"
        stdColumn = f"{metricName}_std"
        if meanColumn in summaryFrame.columns and stdColumn in summaryFrame.columns:
            summaryFrame[f"{metricName}_meanStd"] = [
                formatMeanStd(meanValue, stdValue)
                for meanValue, stdValue in zip(summaryFrame[meanColumn], summaryFrame[stdColumn])
            ]
    return summaryFrame


def _seedLevelSummary(frame, groupColumns, metricColumns):
    if frame.empty:
        return pd.DataFrame()

    availableMetrics = [column for column in metricColumns if column in frame.columns]
    seedColumns = groupColumns + ["seed"]
    seedFrame = (
        frame.groupby(seedColumns, dropna=False)[availableMetrics]
        .mean(numeric_only=True)
        .reset_index()
    )
    return _summaryFromSeedFrame(seedFrame, groupColumns, availableMetrics)


def _summaryFromSeedFrame(seedFrame, groupColumns, metricColumns):
    if seedFrame.empty:
        return pd.DataFrame()

    availableMetrics = [column for column in metricColumns if column in seedFrame.columns]
    summaryFrame = (
        seedFrame.groupby(groupColumns, dropna=False)[availableMetrics]
        .agg(["mean", "std"])
        .reset_index()
    )
    summaryFrame.columns = [
        "_".join([part for part in column if part]) if isinstance(column, tuple) else column
        for column in summaryFrame.columns
    ]
    nRunsFrame = seedFrame.groupby(groupColumns, dropna=False)["seed"].nunique().reset_index(name="n_runs")
    summaryFrame = summaryFrame.merge(nRunsFrame, on=groupColumns, how="left")
    summaryFrame = _formatMeanStdColumns(summaryFrame, availableMetrics)
    if "modelName" in summaryFrame.columns:
        summaryFrame.insert(0, "modelLabel", summaryFrame["modelName"].map(labelModel))
    return summaryFrame


def _writeReportTable(runPaths, tableName, frame):
    _writeFrame(runPaths["tablesDir"] / f"{tableName}.csv", frame)
    _writeMarkdown(runPaths["tablesDir"] / f"{tableName}.md", frame)


def _ensureScenarioMetadata(frame):
    """Fill scenario fields when older log files do not contain them."""
    if frame.empty:
        return frame
    frame = frame.copy()
    if "scenarioName" not in frame.columns:
        frame["scenarioName"] = "none"
    if "scenarioId" not in frame.columns:
        frame["scenarioId"] = frame["scenarioName"]
    if "scenarioType" not in frame.columns:
        frame["scenarioType"] = frame["scenarioName"]
    if "sourceRegime" not in frame.columns:
        frame["sourceRegime"] = frame.get("regimeName", "none")
    if "regimeName" not in frame.columns:
        frame["regimeName"] = frame["sourceRegime"]
    if "targetRegime" not in frame.columns:
        frame["targetRegime"] = "none"
    if "shiftStep" not in frame.columns:
        frame["shiftStep"] = -1
    if "shiftEndStep" not in frame.columns:
        frame["shiftEndStep"] = -1
    if "evalEpisodeId" not in frame.columns:
        frame["evalEpisodeId"] = frame.get("episode", -1)
    if "evalEnvSeed" not in frame.columns:
        frame["evalEnvSeed"] = pd.NA
    return frame


def _makeDistribution(stepFrame, valueColumn, countColumn, shareColumn):
    if stepFrame.empty:
        return pd.DataFrame()
    stepFrame = _ensureScenarioMetadata(stepFrame)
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
        valueColumn,
    ]
    distributionFrame = (
        stepFrame.groupby(groupColumns, dropna=False)
        .size()
        .reset_index(name=countColumn)
    )
    totalFrame = (
        distributionFrame.groupby(groupColumns[:-1], dropna=False)[countColumn]
        .sum()
        .reset_index(name="totalActions")
    )
    distributionFrame = distributionFrame.merge(totalFrame, on=groupColumns[:-1], how="left")
    distributionFrame[shareColumn] = distributionFrame[countColumn] / distributionFrame["totalActions"]
    return distributionFrame


def _makeActionDistribution(stepFrame):
    return _makeDistribution(stepFrame, "selectedAction", "actionCount", "actionShare")


def _makeCategoryDistribution(stepFrame):
    return _makeDistribution(stepFrame, "category", "categoryCount", "categoryShare")

def _conditionGroupColumns():
    return [
        "phase",
        "seed",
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


def _makeShiftSeedFrame(evalFrame, shiftDriftFrame, specialistGapFrame):
    if evalFrame.empty:
        return pd.DataFrame()

    groupColumns = _conditionGroupColumns()
    episodeMetrics = [
        "totalScalarReward",
        "avgScalarReward",
        "totalCostReward",
        "totalNutritionReward",
        "totalWasteReward",
        "validActionRate",
        "mealSlotConsistency",
        "sameSlotSwitchRate",
        "targetWeightedRewardBeforeShift",
        "targetWeightedRewardAfterShift",
        "targetWeightedImmediateChange",
        "recoveryRequired",
        "recoveryObserved",
        "initialDeficitPresent",
        "recoveryTimeWhenRequired",
        "initialPerformanceDeficit",
        "targetWeightedDeficitArea",
    ]
    shiftFrame = evalFrame[evalFrame["scenarioName"].isin(SHIFT_SCENARIOS)].copy()
    availableEpisodeMetrics = [column for column in episodeMetrics if column in shiftFrame.columns]
    seedFrame = (
        shiftFrame.groupby(groupColumns, dropna=False)[availableEpisodeMetrics]
        .mean(numeric_only=True)
        .reset_index()
    )

    mergeColumns = [column for column in groupColumns if column in shiftDriftFrame.columns]
    driftColumns = [
        "pooledEpisodeCount",
        "preTargetActionCount",
        "postTargetActionCount",
        "slotActionDriftL1",
        "categoryDriftL1",
        "fixedBalancedTemporalSlotActionDriftL1",
        "fixedBalancedTemporalCategoryDriftL1",
        "slotActionDriftExcessOverFixedTemporal",
        "categoryDriftExcessOverFixedTemporal",
    ]
    if not shiftDriftFrame.empty:
        seedFrame = seedFrame.merge(
            shiftDriftFrame[mergeColumns + [column for column in driftColumns if column in shiftDriftFrame.columns]],
            on=mergeColumns,
            how="left",
        )

    gapColumns = [
        "testedPostTargetMeanReward",
        "specialistModelName",
        "specialistPostTargetMeanReward",
        "postTargetSpecialistGapMean",
        "postTargetStepCount",
        "postTargetEpisodeCount",
    ]
    mergeColumns = [column for column in groupColumns if column in specialistGapFrame.columns]
    if not specialistGapFrame.empty:
        seedFrame = seedFrame.merge(
            specialistGapFrame[mergeColumns + [column for column in gapColumns if column in specialistGapFrame.columns]],
            on=mergeColumns,
            how="left",
        )
    return seedFrame


def _makeFixedSeedFrame(evalFrame):
    if evalFrame.empty:
        return pd.DataFrame()
    groupColumns = _conditionGroupColumns()
    fixedFrame = evalFrame[evalFrame["scenarioName"] == "fixed"].copy()
    metricColumns = [
        "totalScalarReward",
        "avgScalarReward",
        "totalCostReward",
        "totalNutritionReward",
        "totalWasteReward",
        "validActionRate",
        "mealSlotConsistency",
        "repetitionRate",
        "sameSlotSwitchRate",
    ]
    availableMetrics = [column for column in metricColumns if column in fixedFrame.columns]
    return fixedFrame.groupby(groupColumns, dropna=False)[availableMetrics].mean(numeric_only=True).reset_index()


def _makeConditionSeedFrame(evalFrame, shiftDriftFrame, specialistGapFrame):
    fixedSeedFrame = _makeFixedSeedFrame(evalFrame)
    shiftSeedFrame = _makeShiftSeedFrame(evalFrame, shiftDriftFrame, specialistGapFrame)
    return pd.concat([fixedSeedFrame, shiftSeedFrame], ignore_index=True, sort=False)


def _comparisonMetricColumns(frame):
    candidateColumns = [
        "totalScalarReward",
        "totalCostReward",
        "totalNutritionReward",
        "totalWasteReward",
        "targetWeightedImmediateChange",
        "recoveryRequired",
        "recoveryObserved",
        "initialDeficitPresent",
        "recoveryTimeWhenRequired",
        "initialPerformanceDeficit",
        "targetWeightedDeficitArea",
        "slotActionDriftL1",
        "categoryDriftL1",
        "fixedBalancedTemporalSlotActionDriftL1",
        "fixedBalancedTemporalCategoryDriftL1",
        "slotActionDriftExcessOverFixedTemporal",
        "categoryDriftExcessOverFixedTemporal",
        "postTargetSpecialistGapMean",
        "sameSlotSwitchRate",
    ]
    return [column for column in candidateColumns if column in frame.columns]


def _getSpecialistName(row):
    comparatorRegime = row.get("targetRegime", "none")
    if comparatorRegime == "none" or pd.isna(comparatorRegime):
        comparatorRegime = row.get("regimeName", "none")
    return f"fixed_{comparatorRegime}"


def _makeDifferenceRows(pcFrame, comparatorFrame, comparatorName, comparisonType, metricColumns):
    mergeColumns = [
        "seed",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
    ]
    mergedFrame = pcFrame.merge(
        comparatorFrame,
        on=mergeColumns,
        how="inner",
        suffixes=("_pc", "_comparator"),
    )
    rows = []
    for _, row in mergedFrame.iterrows():
        resultRow = {
            "comparisonType": comparisonType,
            "comparatorName": comparatorName,
            "comparatorLabel": labelModel(comparatorName),
            "seed": row["seed"],
            "scenarioId": row["scenarioId"],
            "scenarioName": row["scenarioName"],
            "scenarioType": row["scenarioType"],
            "sourceRegime": row["sourceRegime"],
            "regimeName": row["regimeName"],
            "targetRegime": row["targetRegime"],
        }
        for metricName in metricColumns:
            pcValue = row.get(f"{metricName}_pc")
            comparatorValue = row.get(f"{metricName}_comparator")
            resultRow[f"{metricName}_pc"] = pcValue
            resultRow[f"{metricName}_comparator"] = comparatorValue
            resultRow[f"{metricName}Diff"] = pcValue - comparatorValue
        rows.append(resultRow)
    return rows


def _makePcComparisonTables(conditionSeedFrame):
    """Compare PC-DQN against baselines and available fixed specialists."""
    metricColumns = _comparisonMetricColumns(conditionSeedFrame)
    if conditionSeedFrame.empty or not metricColumns:
        return pd.DataFrame(), pd.DataFrame()

    pcFrame = conditionSeedFrame[conditionSeedFrame["modelName"] == "pc_dqn"].copy()
    if pcFrame.empty:
        return pd.DataFrame(), pd.DataFrame()

    rows = []
    for comparatorName in ["random_valid", "greedy_immediate"]:
        comparatorFrame = conditionSeedFrame[conditionSeedFrame["modelName"] == comparatorName].copy()
        rows.extend(_makeDifferenceRows(pcFrame, comparatorFrame, comparatorName, "baseline", metricColumns))

    for _, pcRow in pcFrame.iterrows():
        specialistName = _getSpecialistName(pcRow)
        specialistFrame = conditionSeedFrame[
            (conditionSeedFrame["modelName"] == specialistName)
            & (conditionSeedFrame["seed"] == pcRow["seed"])
            & (conditionSeedFrame["scenarioId"] == pcRow["scenarioId"])
        ].copy()
        if specialistFrame.empty:
            continue
        rows.extend(_makeDifferenceRows(pd.DataFrame([pcRow]), specialistFrame, specialistName, "specialist", metricColumns))

    detailFrame = pd.DataFrame(rows)
    if detailFrame.empty:
        return pd.DataFrame(), pd.DataFrame()

    diffMetrics = [f"{metricName}Diff" for metricName in metricColumns]
    summaryColumns = [
        "comparisonType",
        "comparatorName",
        "comparatorLabel",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "regimeName",
        "targetRegime",
    ]
    comparisonSummary = _summaryFromSeedFrame(detailFrame, summaryColumns, diffMetrics)
    consistencySummary = _makeSeedConsistencyTable(detailFrame, summaryColumns)
    return comparisonSummary, consistencySummary


def _makeSeedConsistencyTable(detailFrame, groupColumns):
    rows = []
    for groupValues, groupFrame in detailFrame.groupby(groupColumns, dropna=False):
        row = dict(zip(groupColumns, groupValues))
        row["n_runs"] = int(groupFrame["seed"].nunique())
        checks = {
            "scalarReturnPcHigherShare": ("totalScalarRewardDiff", "higher"),
            "slotActionDriftPcLowerShare": ("slotActionDriftL1Diff", "lower"),
            "categoryDriftPcLowerShare": ("categoryDriftL1Diff", "lower"),
            "targetImmediateChangePcHigherShare": ("targetWeightedImmediateChangeDiff", "higher"),
            "initialDeficitPcLowerShare": ("initialPerformanceDeficitDiff", "lower"),
            "specialistGapPcLowerShare": ("postTargetSpecialistGapMeanDiff", "lower"),
        }
        for outputColumn, (metricColumn, direction) in checks.items():
            if metricColumn not in groupFrame.columns:
                row[outputColumn] = pd.NA
                continue
            metricValues = groupFrame[metricColumn].dropna()
            if metricValues.empty:
                row[outputColumn] = pd.NA
            elif direction == "higher":
                row[outputColumn] = float((metricValues > 0.0).mean())
            else:
                row[outputColumn] = float((metricValues < 0.0).mean())
            row[f"{metricColumn}_mean"] = float(metricValues.mean()) if not metricValues.empty else pd.NA
            row[f"{metricColumn}_std"] = float(metricValues.std()) if len(metricValues) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _makeStabilitySummary(reportTables):
    shiftFrame = reportTables.get("report_shift_stability", pd.DataFrame())
    if shiftFrame.empty:
        return pd.DataFrame()
    wantedColumns = [
        "modelLabel",
        "modelName",
        "modelType",
        "scenarioId",
        "scenarioName",
        "scenarioType",
        "sourceRegime",
        "targetRegime",
        "n_runs",
        "targetWeightedImmediateChange_mean",
        "targetWeightedImmediateChange_std",
        "targetWeightedImmediateChange_meanStd",
        "recoveryRequired_mean",
        "recoveryObserved_mean",
        "initialDeficitPresent_mean",
        "recoveryTimeWhenRequired_mean",
        "recoveryTimeWhenRequired_std",
        "recoveryTimeWhenRequired_meanStd",
        "initialPerformanceDeficit_mean",
        "initialPerformanceDeficit_meanStd",
        "targetWeightedDeficitArea_mean",
        "targetWeightedDeficitArea_meanStd",
        "slotActionDriftL1_mean",
        "slotActionDriftL1_std",
        "slotActionDriftL1_meanStd",
        "fixedBalancedTemporalSlotActionDriftL1_mean",
        "slotActionDriftExcessOverFixedTemporal_mean",
        "categoryDriftL1_mean",
        "categoryDriftL1_std",
        "categoryDriftL1_meanStd",
        "postTargetSpecialistGapMean_mean",
        "postTargetSpecialistGapMean_std",
        "postTargetSpecialistGapMean_meanStd",
    ]
    return shiftFrame[[column for column in wantedColumns if column in shiftFrame.columns]].copy()


def _makePairedNonDominanceScenarioTypeSummary(evalFrame):
    if evalFrame.empty or "isPairedEmpiricalNonDominated" not in evalFrame.columns:
        return pd.DataFrame()
    dominanceFrame = evalFrame.copy()
    dominanceFrame["scenarioGroup"] = dominanceFrame["scenarioName"].apply(lambda value: "fixed" if value == "fixed" else "shift")
    dominanceFrame["pairedEmpiricalNonDominated"] = dominanceFrame["isPairedEmpiricalNonDominated"].astype(float)
    summaryFrame = _seedLevelSummary(
        dominanceFrame,
        ["modelName", "modelType", "scenarioGroup"],
        ["pairedEmpiricalNonDominated"],
    )
    return summaryFrame.rename(
        columns={
            "pairedEmpiricalNonDominated_mean": "pairedEmpiricalNonDominatedShare_mean",
            "pairedEmpiricalNonDominated_std": "pairedEmpiricalNonDominatedShare_std",
            "pairedEmpiricalNonDominated_meanStd": "pairedEmpiricalNonDominatedShare_meanStd",
        }
    )


def _makeDiagnosticLegacyShiftMetrics(rawEvalEpisodeFrame):
    if rawEvalEpisodeFrame is None or rawEvalEpisodeFrame.empty:
        return pd.DataFrame()
    frame = _ensureScenarioMetadata(rawEvalEpisodeFrame)
    frame = frame[frame["scenarioName"].isin(SHIFT_SCENARIOS)].copy()
    legacyColumns = [
        "policyDriftL1",
        "actionDistributionDriftL1",
        "targetWeightedRewardDrop",
        "rewardDropAfterShiftDiagnostic",
        "recoveryTimeDiagnostic",
        "targetWeightedRecoveryTime",
    ]
    availableColumns = [column for column in legacyColumns if column in frame.columns]
    if not availableColumns:
        return pd.DataFrame()
    return _seedLevelSummary(
        frame,
        [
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
        ],
        availableColumns,
    )


def _prepareRecoveryReport(recoverySensitivityFrame):
    if recoverySensitivityFrame.empty:
        return pd.DataFrame()
    recoveryReport = recoverySensitivityFrame.copy()
    if "modelName" in recoveryReport.columns:
        recoveryReport.insert(0, "modelLabel", recoveryReport["modelName"].map(labelModel))
    metricNames = [
        "recoveryRequiredShare",
        "recoveryObservedShare",
        "initialDeficitPresentShare",
        "recoveryTimeWhenRequired",
        "initialPerformanceDeficit",
        "targetWeightedDeficitArea",
        "targetWeightedImmediateChange",
    ]
    return _formatMeanStdColumns(recoveryReport, metricNames)


def _prepareGradualReport(gradualTransitionFrame):
    if gradualTransitionFrame.empty:
        return pd.DataFrame()
    gradualReport = gradualTransitionFrame.copy()
    if "modelName" in gradualReport.columns:
        gradualReport.insert(0, "modelLabel", gradualReport["modelName"].map(labelModel))
    metricNames = [
        "transitionScalarReward",
        "transitionScalarRewardEpisodeStd",
        "transitionCostReward",
        "transitionNutritionReward",
        "transitionWasteReward",
        "transitionTargetRescoredReward",
        "transitionTargetRescoredRewardEpisodeStd",
        "transitionEpisodeCount",
    ]
    return _formatMeanStdColumns(gradualReport, metricNames)


def _prepareShiftTrajectoryReport(shiftTrajectoryFrame):
    if shiftTrajectoryFrame.empty:
        return pd.DataFrame()
    trajectoryReport = shiftTrajectoryFrame.copy()
    if "modelName" in trajectoryReport.columns:
        trajectoryReport.insert(0, "modelLabel", trajectoryReport["modelName"].map(labelModel))
    trajectoryReport.insert(
        1,
        "scenarioLabel",
        [
            labelScenario(row["scenarioId"], row.get("scenarioName"), row.get("targetRegime"))
            for _, row in trajectoryReport.iterrows()
        ],
    )
    metricNames = [
        "targetRescoredReward",
        "scalarReward",
        "costReward",
        "nutritionReward",
        "wasteReward",
    ]
    return _formatMeanStdColumns(trajectoryReport, metricNames)


def _mergeNonDominance(reportFrame, dominanceFrame):
    if reportFrame.empty or dominanceFrame.empty:
        return reportFrame.copy()
    dominanceColumns = [
        "modelName",
        "scenarioId",
        "pairedEmpiricalNonDominatedShare_mean",
        "pairedEmpiricalNonDominatedShare_std",
        "pairedEmpiricalNonDominatedShare_meanStd",
    ]
    availableColumns = [column for column in dominanceColumns if column in dominanceFrame.columns]
    mergedFrame = reportFrame.merge(
        dominanceFrame[availableColumns],
        on=["modelName", "scenarioId"],
        how="left",
    )
    return mergedFrame


def _makeFixedTradeoffsMain(reportTables):
    fixedFrame = reportTables.get("report_fixed_preferences", pd.DataFrame())
    dominanceFrame = reportTables.get("report_paired_non_dominance", pd.DataFrame())
    if fixedFrame.empty:
        return pd.DataFrame()

    mainFrame = fixedFrame[fixedFrame["modelName"] == "pc_dqn"].copy()
    mainFrame = _mergeNonDominance(mainFrame, dominanceFrame)
    mainFrame.insert(0, "regimeLabel", mainFrame["regimeName"].map(labelRegime))
    mainFrame["_order"] = mainFrame["regimeName"].map(lambda value: orderIndex(value, FIXED_REGIME_ORDER))
    mainFrame = mainFrame.sort_values("_order").drop(columns=["_order"])

    wantedColumns = [
        "regimeLabel",
        "regimeName",
        "scenarioId",
        "totalScalarReward_mean",
        "totalScalarReward_std",
        "totalScalarReward_meanStd",
        "totalCostReward_mean",
        "totalCostReward_std",
        "totalCostReward_meanStd",
        "totalNutritionReward_mean",
        "totalNutritionReward_std",
        "totalNutritionReward_meanStd",
        "totalWasteReward_mean",
        "totalWasteReward_std",
        "totalWasteReward_meanStd",
        "pairedEmpiricalNonDominatedShare_mean",
        "pairedEmpiricalNonDominatedShare_std",
        "pairedEmpiricalNonDominatedShare_meanStd",
        "n_runs",
    ]
    return mainFrame[[column for column in wantedColumns if column in mainFrame.columns]].copy()


def _makeFixedComparatorsMain(reportTables):
    fixedFrame = reportTables.get("report_fixed_preferences", pd.DataFrame())
    dominanceFrame = reportTables.get("report_paired_non_dominance", pd.DataFrame())
    if fixedFrame.empty:
        return pd.DataFrame()

    enrichedFrame = _mergeNonDominance(fixedFrame, dominanceFrame)
    regimes = ["balanced", "strong_cost", "strong_nutrition", "strong_waste"]
    rows = []
    for regimeName in regimes:
        scenarioId = f"fixed_{regimeName}"
        scenarioFrame = enrichedFrame[enrichedFrame["scenarioId"] == scenarioId]
        if scenarioFrame.empty:
            continue
        specialistName = f"fixed_{regimeName}"
        modelNames = {
            "pc": "pc_dqn",
            "specialist": specialistName,
            "greedy": "greedy_immediate",
            "random": "random_valid",
        }
        row = {
            "regimeLabel": labelRegime(regimeName),
            "regimeName": regimeName,
            "scenarioId": scenarioId,
            "specialistModelName": specialistName,
            "specialistLabel": labelModel(specialistName),
        }
        for prefix, modelName in modelNames.items():
            modelFrame = scenarioFrame[scenarioFrame["modelName"] == modelName]
            if modelFrame.empty:
                continue
            modelRow = modelFrame.iloc[0]
            for metricName in ["totalScalarReward", "pairedEmpiricalNonDominatedShare"]:
                for suffix in ["mean", "std", "meanStd"]:
                    sourceColumn = f"{metricName}_{suffix}"
                    if sourceColumn in modelRow.index:
                        row[f"{prefix}_{metricName}_{suffix}"] = modelRow[sourceColumn]
            if prefix == "pc":
                row["n_runs"] = modelRow.get("n_runs", pd.NA)
        rows.append(row)
    return pd.DataFrame(rows)


def _makePcShiftMain(reportTables):
    shiftFrame = reportTables.get("report_shift_stability", pd.DataFrame())
    if shiftFrame.empty:
        return pd.DataFrame()

    mainFrame = shiftFrame[
        (shiftFrame["modelName"] == "pc_dqn")
        & (shiftFrame["scenarioId"].isin(SHIFT_SCENARIO_ORDER))
    ].copy()
    if mainFrame.empty:
        return mainFrame

    mainFrame.insert(0, "scenarioLabel", [labelScenario(row["scenarioId"], row["scenarioName"], row["targetRegime"]) for _, row in mainFrame.iterrows()])
    renameColumns = {
        "recoveryRequired_mean": "recoveryRequiredShare_mean",
        "recoveryRequired_std": "recoveryRequiredShare_std",
        "recoveryRequired_meanStd": "recoveryRequiredShare_meanStd",
        "recoveryObserved_mean": "recoveryObservedShare_mean",
        "recoveryObserved_std": "recoveryObservedShare_std",
        "recoveryObserved_meanStd": "recoveryObservedShare_meanStd",
        "initialDeficitPresent_mean": "initialDeficitPresentShare_mean",
        "initialDeficitPresent_std": "initialDeficitPresentShare_std",
        "initialDeficitPresent_meanStd": "initialDeficitPresentShare_meanStd",
    }
    mainFrame = mainFrame.rename(columns=renameColumns)
    mainFrame["_order"] = mainFrame["scenarioId"].map(lambda value: orderIndex(value, SHIFT_SCENARIO_ORDER))
    mainFrame = mainFrame.sort_values("_order").drop(columns=["_order"])

    wantedMetrics = [
        "targetWeightedRewardBeforeShift",
        "targetWeightedRewardAfterShift",
        "targetWeightedImmediateChange",
        "initialPerformanceDeficit",
        "recoveryRequiredShare",
        "recoveryObservedShare",
        "recoveryTimeWhenRequired",
        "targetWeightedDeficitArea",
        "slotActionDriftL1",
        "fixedBalancedTemporalSlotActionDriftL1",
        "slotActionDriftExcessOverFixedTemporal",
        "categoryDriftL1",
        "postTargetSpecialistGapMean",
    ]
    wantedColumns = [
        "scenarioLabel",
        "scenarioId",
        "scenarioName",
        "targetRegime",
        "shiftStep",
        "shiftEndStep",
    ]
    for metricName in wantedMetrics:
        wantedColumns.extend([f"{metricName}_mean", f"{metricName}_std", f"{metricName}_meanStd"])
    wantedColumns.append("n_runs")
    return mainFrame[[column for column in wantedColumns if column in mainFrame.columns]].copy()


def _makeRecoveryWasteSensitivityMain(reportTables):
    recoveryFrame = reportTables.get("report_recovery_sensitivity", pd.DataFrame())
    if recoveryFrame.empty:
        return pd.DataFrame()

    mainFrame = recoveryFrame[
        (recoveryFrame["modelName"] == "pc_dqn")
        & (recoveryFrame["targetRegime"] == "strong_waste")
        & (recoveryFrame["scenarioName"].isin(SHIFT_SCENARIOS))
        & (recoveryFrame["recovery_threshold"].isin([0.85, 0.90, 0.95]))
    ].copy()
    if mainFrame.empty:
        return mainFrame

    mainFrame.insert(0, "scenarioLabel", [labelScenario(row["scenarioId"], row["scenarioName"], row["targetRegime"]) for _, row in mainFrame.iterrows()])
    mainFrame["_scenarioOrder"] = mainFrame["scenarioId"].map(lambda value: orderIndex(value, SHIFT_SCENARIO_ORDER))
    mainFrame = mainFrame.sort_values(["_scenarioOrder", "recovery_threshold"]).drop(columns=["_scenarioOrder"])
    wantedMetrics = [
        "recoveryRequiredShare",
        "recoveryObservedShare",
        "recoveryTimeWhenRequired",
        "targetWeightedDeficitArea",
    ]
    wantedColumns = [
        "scenarioLabel",
        "scenarioId",
        "scenarioName",
        "targetRegime",
        "recovery_threshold",
    ]
    for metricName in wantedMetrics:
        wantedColumns.extend([f"{metricName}_mean", f"{metricName}_std", f"{metricName}_meanStd"])
    wantedColumns.append("n_runs")
    return mainFrame[[column for column in wantedColumns if column in mainFrame.columns]].copy()


def _makeMetricComplementarityTable(reportTables):
    fixedFrame = reportTables.get("report_fixed_preferences", pd.DataFrame())
    shiftFrame = reportTables.get("report_shift_stability", pd.DataFrame())
    dominanceFrame = reportTables.get("report_paired_non_dominance", pd.DataFrame())
    if dominanceFrame.empty:
        return pd.DataFrame()

    cases = [
        ("Fixed Strong Nutrition", "fixed_strong_nutrition", "fixed"),
        ("Abrupt -> Strong Cost", "abrupt_balanced_to_strong_cost", "shift"),
        ("Abrupt -> Strong Waste", "abrupt_balanced_to_strong_waste", "shift"),
        ("Gradual -> Strong Waste", "gradual_balanced_to_strong_waste", "shift"),
    ]
    rows = []
    for caseLabel, scenarioId, caseType in cases:
        resultRow = {
            "caseLabel": caseLabel,
            "scenarioId": scenarioId,
            "caseType": caseType,
        }
        if caseType == "fixed":
            sourceFrame = fixedFrame[(fixedFrame["modelName"] == "pc_dqn") & (fixedFrame["scenarioId"] == scenarioId)]
            metricNames = ["totalScalarReward", "totalCostReward", "totalNutritionReward", "totalWasteReward"]
        else:
            sourceFrame = shiftFrame[(shiftFrame["modelName"] == "pc_dqn") & (shiftFrame["scenarioId"] == scenarioId)]
            metricNames = [
                "totalScalarReward",
                "targetWeightedImmediateChange",
                "slotActionDriftExcessOverFixedTemporal",
                "targetWeightedDeficitArea",
                "postTargetSpecialistGapMean",
            ]
        if not sourceFrame.empty:
            sourceRow = sourceFrame.iloc[0]
            resultRow["targetRegime"] = sourceRow.get("targetRegime", sourceRow.get("regimeName", ""))
            resultRow["n_runs"] = sourceRow.get("n_runs", pd.NA)
            for metricName in metricNames:
                for suffix in ["mean", "std", "meanStd"]:
                    sourceColumn = f"{metricName}_{suffix}"
                    if sourceColumn in sourceRow.index:
                        resultRow[sourceColumn] = sourceRow[sourceColumn]

        dominanceRow = dominanceFrame[
            (dominanceFrame["modelName"] == "pc_dqn")
            & (dominanceFrame["scenarioId"] == scenarioId)
        ]
        if not dominanceRow.empty:
            dominanceRow = dominanceRow.iloc[0]
            for suffix in ["mean", "std", "meanStd"]:
                sourceColumn = f"pairedEmpiricalNonDominatedShare_{suffix}"
                if sourceColumn in dominanceRow.index:
                    resultRow[sourceColumn] = dominanceRow[sourceColumn]
        rows.append(resultRow)
    return pd.DataFrame(rows)


def _makeReportTables(
    runPaths,
    evalEpisodeFrame,
    recoverySensitivityFrame,
    shiftDriftFrame=None,
    specialistGapFrame=None,
    gradualTransitionFrame=None,
    shiftTrajectoryFrame=None,
    rawEvalEpisodeFrame=None,
):
    reportTables = {}
    evalFrame = _ensureScenarioMetadata(evalEpisodeFrame)
    if evalFrame.empty:
        return reportTables
    if "isPairedEmpiricalNonDominated" not in evalFrame.columns:
        evalFrame = addPairedEmpiricalNonDominanceColumns(evalFrame)

    shiftDriftFrame = shiftDriftFrame if shiftDriftFrame is not None else pd.DataFrame()
    specialistGapFrame = specialistGapFrame if specialistGapFrame is not None else pd.DataFrame()
    gradualTransitionFrame = gradualTransitionFrame if gradualTransitionFrame is not None else pd.DataFrame()
    shiftTrajectoryFrame = shiftTrajectoryFrame if shiftTrajectoryFrame is not None else pd.DataFrame()
    conditionSeedFrame = _makeConditionSeedFrame(evalFrame, shiftDriftFrame, specialistGapFrame)

    fixedSeedFrame = conditionSeedFrame[conditionSeedFrame["scenarioName"] == "fixed"].copy()
    fixedMetrics = [
        "totalScalarReward",
        "totalCostReward",
        "totalNutritionReward",
        "totalWasteReward",
        "repetitionRate",
        "validActionRate",
    ]
    reportTables["report_fixed_preferences"] = _summaryFromSeedFrame(
        fixedSeedFrame,
        ["modelName", "modelType", "scenarioId", "sourceRegime", "regimeName", "targetRegime"],
        fixedMetrics,
    )

    shiftSeedFrame = conditionSeedFrame[conditionSeedFrame["scenarioName"].isin(SHIFT_SCENARIOS)].copy()
    shiftMetrics = [
        "totalScalarReward",
        "targetWeightedRewardBeforeShift",
        "targetWeightedRewardAfterShift",
        "targetWeightedImmediateChange",
        "recoveryRequired",
        "recoveryObserved",
        "initialDeficitPresent",
        "recoveryTimeWhenRequired",
        "initialPerformanceDeficit",
        "targetWeightedDeficitArea",
        "sameSlotSwitchRate",
        "slotActionDriftL1",
        "categoryDriftL1",
        "fixedBalancedTemporalSlotActionDriftL1",
        "fixedBalancedTemporalCategoryDriftL1",
        "slotActionDriftExcessOverFixedTemporal",
        "categoryDriftExcessOverFixedTemporal",
        "testedPostTargetMeanReward",
        "specialistPostTargetMeanReward",
        "postTargetSpecialistGapMean",
    ]
    reportTables["report_shift_stability"] = _summaryFromSeedFrame(
        shiftSeedFrame,
        [
            "modelName",
            "modelType",
            "scenarioId",
            "scenarioName",
            "scenarioType",
            "sourceRegime",
            "targetRegime",
            "shiftStep",
            "shiftEndStep",
        ],
        shiftMetrics,
    )

    reportTables["report_recovery_sensitivity"] = _prepareRecoveryReport(recoverySensitivityFrame)

    dominanceFrame = evalFrame.copy()
    dominanceFrame["pairedEmpiricalNonDominated"] = dominanceFrame["isPairedEmpiricalNonDominated"].astype(float)
    reportTables["report_paired_non_dominance"] = _seedLevelSummary(
        dominanceFrame,
        [
            "modelName",
            "modelType",
            "scenarioId",
            "scenarioName",
            "scenarioType",
            "sourceRegime",
            "regimeName",
            "targetRegime",
        ],
        ["pairedEmpiricalNonDominated"],
    ).rename(
        columns={
            "pairedEmpiricalNonDominated_mean": "pairedEmpiricalNonDominatedShare_mean",
            "pairedEmpiricalNonDominated_std": "pairedEmpiricalNonDominatedShare_std",
            "pairedEmpiricalNonDominated_meanStd": "pairedEmpiricalNonDominatedShare_meanStd",
        }
    )
    reportTables["report_paired_non_dominance_by_scenario_type"] = _makePairedNonDominanceScenarioTypeSummary(evalFrame)
    reportTables["report_gradual_transition_profile"] = _prepareGradualReport(gradualTransitionFrame)
    reportTables["report_shift_trajectory_profile"] = _prepareShiftTrajectoryReport(shiftTrajectoryFrame)
    reportTables["report_model_labels"] = makeModelLabelTable(evalFrame["modelName"].unique())
    reportTables["report_pc_comparisons"], reportTables["report_seed_consistency"] = _makePcComparisonTables(conditionSeedFrame)
    reportTables["report_stability_summary"] = _makeStabilitySummary(reportTables)

    # Build the compact main-report tables from the exhaustive report tables above.
    reportTables["report_fixed_tradeoffs_main"] = _makeFixedTradeoffsMain(reportTables)
    reportTables["report_fixed_comparators_main"] = _makeFixedComparatorsMain(reportTables)
    reportTables["report_shift_pc_main"] = _makePcShiftMain(reportTables)
    reportTables["report_recovery_waste_sensitivity"] = _makeRecoveryWasteSensitivityMain(reportTables)
    reportTables["report_metric_complementarity"] = _makeMetricComplementarityTable(reportTables)
    reportTables["report_key_results"] = _makeKeyResultsTable(reportTables)
    reportTables["diagnostic_legacy_shift_metrics"] = _makeDiagnosticLegacyShiftMetrics(rawEvalEpisodeFrame)

    for tableName, tableFrame in reportTables.items():
        _writeReportTable(runPaths, tableName, tableFrame)
    return reportTables


def _copyMetricColumns(sourceRow, resultRow, metricNames):
    for metricName in metricNames:
        for suffix in ["mean", "std", "meanStd"]:
            columnName = f"{metricName}_{suffix}"
            if columnName in sourceRow.index:
                resultRow[columnName] = sourceRow[columnName]
    return resultRow


def _makeKeyResultsTable(reportTables):
    """Compact dissertation table covering fixed preferences and preference shifts."""
    rows = []
    fixedFrame = reportTables.get("report_fixed_preferences", pd.DataFrame())
    fixedMetrics = ["totalScalarReward", "totalCostReward", "totalNutritionReward", "totalWasteReward"]
    for _, row in fixedFrame.iterrows():
        resultRow = {
            "section": "RQ1 fixed preferences",
            "modelLabel": row.get("modelLabel", ""),
            "modelName": row.get("modelName", ""),
            "scenarioId": row.get("scenarioId", ""),
            "scenarioName": "fixed",
            "scenarioType": "fixed",
            "sourceRegime": row.get("sourceRegime", row.get("regimeName", "")),
            "regimeName": row.get("regimeName", ""),
            "targetRegime": row.get("targetRegime", row.get("regimeName", "")),
            "n_runs": row.get("n_runs", ""),
        }
        rows.append(_copyMetricColumns(row, resultRow, fixedMetrics))

    shiftFrame = reportTables.get("report_shift_stability", pd.DataFrame())
    if not shiftFrame.empty:
        targetSpecialists = {
            "strong_cost": "fixed_strong_cost",
            "strong_nutrition": "fixed_strong_nutrition",
            "strong_waste": "fixed_strong_waste",
        }
        keepMask = shiftFrame["scenarioId"].isin(SHIFT_SCENARIO_ORDER) & (
            (shiftFrame["modelName"] == "pc_dqn")
            | shiftFrame.apply(
                lambda row: row["modelName"] == targetSpecialists.get(row["targetRegime"], ""),
                axis=1,
            )
        )
        shiftFrame = shiftFrame[keepMask].copy()
        shiftFrame["_scenarioOrder"] = shiftFrame["scenarioId"].map(lambda value: orderIndex(value, SHIFT_SCENARIO_ORDER))
        shiftFrame["_modelOrder"] = shiftFrame["modelName"].map(lambda value: 0 if value == "pc_dqn" else 1)
        shiftFrame = shiftFrame.sort_values(["_scenarioOrder", "_modelOrder"]).drop(columns=["_scenarioOrder", "_modelOrder"])
    shiftMetrics = [
        "totalScalarReward",
        "targetWeightedImmediateChange",
        "initialDeficitPresent",
        "recoveryTimeWhenRequired",
        "initialPerformanceDeficit",
        "targetWeightedDeficitArea",
        "slotActionDriftL1",
        "categoryDriftL1",
        "postTargetSpecialistGapMean",
    ]
    for _, row in shiftFrame.iterrows():
        resultRow = {
            "section": "RQ2 preference shifts",
            "modelLabel": row.get("modelLabel", ""),
            "modelName": row.get("modelName", ""),
            "scenarioId": row.get("scenarioId", ""),
            "scenarioName": row.get("scenarioName", ""),
            "scenarioType": row.get("scenarioType", row.get("scenarioName", "")),
            "sourceRegime": row.get("sourceRegime", "balanced"),
            "regimeName": "balanced",
            "targetRegime": row.get("targetRegime", ""),
            "n_runs": row.get("n_runs", ""),
        }
        rows.append(_copyMetricColumns(row, resultRow, shiftMetrics))

    return pd.DataFrame(rows)


def aggregateRun(config, runPaths):
    """Rebuild report tables from the existing run logs."""
    trainEpisodeFrame = readCsvIfExists(runPaths["logsDir"] / "train_episode_logs.csv")
    rawEvalEpisodeFrame = readCsvIfExists(runPaths["logsDir"] / "eval_episode_logs.csv")
    evalStepFrame = readCsvIfExists(runPaths["logsDir"] / "eval_step_logs.csv")

    if not evalStepFrame.empty:
        evalEpisodeFrame = summariseStepLogs(
            evalStepFrame,
            recoveryWindow=int(config["environment"].get("recoveryWindow", 3)),
            recoveryThreshold=float(config["environment"].get("recovery_threshold", 0.90)),
        )
    else:
        evalEpisodeFrame = rawEvalEpisodeFrame.copy()

    if not evalEpisodeFrame.empty:
        evalEpisodeFrame = _ensureScenarioMetadata(evalEpisodeFrame)
        evalEpisodeFrame = addPairedEmpiricalNonDominanceColumns(evalEpisodeFrame)

    allEpisodeFrame = pd.concat([trainEpisodeFrame, evalEpisodeFrame], ignore_index=True, sort=False)
    aggregateFrame = summariseAcrossSeeds(allEpisodeFrame) if not allEpisodeFrame.empty else pd.DataFrame()
    recoveryThresholds = config["environment"].get("recovery_sensitivity_thresholds", [0.85, 0.90, 0.95])
    recoverySensitivityFrame = makeRecoverySensitivity(
        evalStepFrame,
        thresholds=recoveryThresholds,
        recoveryWindow=int(config["environment"].get("recoveryWindow", 3)),
    )
    shiftDriftFrame = makeShiftDriftFrame(evalStepFrame)
    specialistGapFrame = makePostTargetSpecialistGapFrame(evalStepFrame)
    gradualTransitionFrame = makeGradualTransitionProfile(evalStepFrame)
    shiftTrajectoryFrame = makeShiftTrajectoryProfile(evalStepFrame)

    objectiveColumns = [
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
        "totalScalarReward",
        "avgScalarReward",
        "totalCostReward",
        "totalNutritionReward",
        "totalWasteReward",
        "avgCostReward",
        "avgNutritionReward",
        "avgWasteReward",
        "isPairedEmpiricalNonDominated",
    ]
    availableObjectiveColumns = [column for column in objectiveColumns if column in evalEpisodeFrame.columns]
    objectiveFrame = evalEpisodeFrame[availableObjectiveColumns].copy() if not evalEpisodeFrame.empty else pd.DataFrame()

    pairedOutcomeFrame = (
        evalEpisodeFrame.groupby(
            ["scenarioId", "scenarioName", "scenarioType", "sourceRegime", "regimeName", "targetRegime", "modelName", "modelType"],
            dropna=False,
        )["isPairedEmpiricalNonDominated"]
        .agg(pairedEmpiricalNonDominatedCount="sum", evaluationCount="count")
        .reset_index()
        if not evalEpisodeFrame.empty and "isPairedEmpiricalNonDominated" in evalEpisodeFrame.columns
        else pd.DataFrame()
    )
    if not pairedOutcomeFrame.empty:
        pairedOutcomeFrame["pairedEmpiricalNonDominatedShare"] = (
            pairedOutcomeFrame["pairedEmpiricalNonDominatedCount"] / pairedOutcomeFrame["evaluationCount"]
        )

    actionDistributionFrame = _makeActionDistribution(evalStepFrame)
    categoryDistributionFrame = _makeCategoryDistribution(evalStepFrame)
    reportTables = _makeReportTables(
        runPaths,
        evalEpisodeFrame,
        recoverySensitivityFrame,
        shiftDriftFrame=shiftDriftFrame,
        specialistGapFrame=specialistGapFrame,
        gradualTransitionFrame=gradualTransitionFrame,
        shiftTrajectoryFrame=shiftTrajectoryFrame,
        rawEvalEpisodeFrame=rawEvalEpisodeFrame,
    )

    _writeFrame(runPaths["tablesDir"] / "episode_summary.csv", allEpisodeFrame)
    _writeFrame(runPaths["tablesDir"] / "aggregate_summary.csv", aggregateFrame)
    _writeFrame(runPaths["tablesDir"] / "objective_tradeoffs.csv", objectiveFrame)
    _writeFrame(runPaths["tablesDir"] / "paired_non_dominance_outcomes.csv", pairedOutcomeFrame)
    _writeFrame(runPaths["tablesDir"] / "recovery_sensitivity.csv", recoverySensitivityFrame)
    _writeFrame(runPaths["tablesDir"] / "shift_drift.csv", shiftDriftFrame)
    _writeFrame(runPaths["tablesDir"] / "post_target_specialist_gap.csv", specialistGapFrame)
    _writeFrame(runPaths["tablesDir"] / "gradual_transition_profile.csv", gradualTransitionFrame)
    _writeFrame(runPaths["tablesDir"] / "shift_trajectory_profile.csv", shiftTrajectoryFrame)
    _writeFrame(runPaths["tablesDir"] / "action_distribution.csv", actionDistributionFrame)
    _writeFrame(runPaths["tablesDir"] / "category_distribution.csv", categoryDistributionFrame)

    return {
        "episodeSummary": allEpisodeFrame,
        "aggregateSummary": aggregateFrame,
        "objectiveTradeoffs": objectiveFrame,
        "pairedNonDominanceOutcomes": pairedOutcomeFrame,
        "recoverySensitivity": recoverySensitivityFrame,
        "shiftDrift": shiftDriftFrame,
        "postTargetSpecialistGap": specialistGapFrame,
        "gradualTransitionProfile": gradualTransitionFrame,
        "shiftTrajectoryProfile": shiftTrajectoryFrame,
        "actionDistribution": actionDistributionFrame,
        "categoryDistribution": categoryDistributionFrame,
        **reportTables,
    }
