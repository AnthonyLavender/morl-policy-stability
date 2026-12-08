from pathlib import Path
import os

# Keep Matplotlib cache writes inside the project, which helps on managed Windows
# environments where the user home cache may be locked down.
projectRoot = Path(__file__).resolve().parents[2]
matplotlibCacheDir = projectRoot / "outputs" / "matplotlib-cache"
matplotlibCacheDir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlibCacheDir))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.logging import readCsvIfExists
from src.utils.reporting import (
    FIXED_REGIME_ORDER,
    MODEL_ORDER,
    SCENARIO_ORDER,
    TARGET_ORDER,
    labelModel,
    labelRegime,
    orderIndex,
)


def _saveFigure(outputPath):
    outputPath = Path(outputPath)
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(outputPath, dpi=160)
    plt.close()


def _saveReportFigure(outputStem):
    outputStem = Path(outputStem)
    outputStem.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(outputStem.with_suffix(".png"), dpi=300)
    plt.savefig(outputStem.with_suffix(".pdf"))
    plt.close()
    return [outputStem.with_suffix(".png"), outputStem.with_suffix(".pdf")]


def _setReportStyle():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.figsize": (7.2, 4.6),
        }
    )


def _ensureSeedColumn(frame):
    frame = frame.copy()
    if "seed" not in frame.columns:
        frame["seed"] = 0
    return frame


def _stepRewardSummaryBySeed(stepFrame, rewardColumn="scalarReward"):
    frame = _ensureSeedColumn(stepFrame)
    seedFrame = (
        frame.groupby(["modelName", "seed", "step"], dropna=False)[rewardColumn]
        .mean()
        .reset_index(name=rewardColumn)
    )
    summaryFrame = (
        seedFrame.groupby(["modelName", "step"], dropna=False)[rewardColumn]
        .agg(meanReward="mean", stdReward="std")
        .reset_index()
        .fillna({"stdReward": 0.0})
    )
    return summaryFrame


def _comparisonLabel(frame):
    labels = []
    for _, row in frame.iterrows():
        targetLabel = str(row.get("targetRegime", "")).replace("_", " ")
        scenarioLabel = str(row.get("scenarioName", "")).title()
        modelLabel = row.get("modelLabel", labelModel(row.get("modelName", "")))
        labels.append(f"{scenarioLabel} {targetLabel}\n{modelLabel}".strip())
    return labels


def _selectedDissertationScenarios(frame):
    if frame.empty or "scenarioId" not in frame.columns:
        return frame
    wantedScenarioIds = [
        "fixed_balanced",
        "abrupt_balanced_to_strong_cost",
        "abrupt_balanced_to_strong_nutrition",
        "gradual_balanced_to_strong_nutrition",
    ]
    selectedFrame = frame[frame["scenarioId"].isin(wantedScenarioIds)].copy()
    return selectedFrame if not selectedFrame.empty else frame


def _barWithOptionalErrors(axis, xValues, means, stds=None, **kwargs):
    if stds is None:
        return axis.bar(xValues, means, **kwargs)
    return axis.bar(
        xValues,
        means,
        yerr=stds,
        error_kw={"elinewidth": 0.8, "capsize": 2.5, "capthick": 0.8},
        **kwargs,
    )


def plotTrainingCurves(runPaths):
    trainFrame = readCsvIfExists(runPaths["logsDir"] / "train_episode_logs.csv")
    if trainFrame.empty:
        return None

    plt.figure(figsize=(10, 6))
    for modelName, modelFrame in trainFrame.groupby("modelName"):
        curveFrame = modelFrame.groupby("episode")["totalScalarReward"].mean().reset_index()
        curveFrame["smoothedReturn"] = curveFrame["totalScalarReward"].rolling(25, min_periods=1).mean()
        plt.plot(curveFrame["episode"], curveFrame["smoothedReturn"], label=modelName, linewidth=1.4)
    plt.xlabel("Training episode")
    plt.ylabel("Smoothed scalar return")
    plt.title("Training curves")
    plt.legend(fontsize=8)
    outputPath = runPaths["plotsDir"] / "training_curves.png"
    _saveFigure(outputPath)
    return outputPath


def plotTradeoffs(runPaths):
    tradeoffFrame = readCsvIfExists(runPaths["tablesDir"] / "objective_tradeoffs.csv")
    if tradeoffFrame.empty:
        return None

    summaryFrame = (
        tradeoffFrame.groupby(["modelName", "modelType", "scenarioName", "regimeName", "targetRegime"], dropna=False)[
            ["totalCostReward", "totalNutritionReward", "totalWasteReward"]
        ]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(9, 6))
    for modelType, typeFrame in summaryFrame.groupby("modelType"):
        plt.scatter(
            typeFrame["totalCostReward"],
            typeFrame["totalNutritionReward"],
            s=30 + 8 * typeFrame["totalWasteReward"],
            alpha=0.72,
            label=modelType,
        )
    plt.xlabel("Total cost reward")
    plt.ylabel("Total nutrition reward")
    plt.title("Objective trade-offs")
    plt.legend(fontsize=8)
    outputPath = runPaths["plotsDir"] / "tradeoffs.png"
    _saveFigure(outputPath)
    return outputPath


def plotShifts(runPaths):
    stepFrame = readCsvIfExists(runPaths["logsDir"] / "eval_step_logs.csv")
    if stepFrame.empty:
        return []

    shiftFrame = stepFrame[stepFrame["scenarioName"].isin(["abrupt", "gradual"])].copy()
    if shiftFrame.empty:
        return []

    plotPaths = []
    diagnosticPath = _plotShiftFrame(
        shiftFrame,
        runPaths["plotsDir"] / "shift_recovery_diagnostic.png",
        title="Diagnostic reward during all preference shifts",
    )
    if diagnosticPath is not None:
        plotPaths.append(diagnosticPath)

    dissertationComparisons = [
        {
            "outputName": "shift_dissertation_abrupt_strong_nutrition.png",
            "modelNames": ["pc_dqn", "fixed_strong_nutrition"],
            "scenarioNames": ["abrupt"],
            "targetRegimes": ["strong_nutrition"],
            "title": "Abrupt shift: balanced to strong nutrition",
        },
        {
            "outputName": "shift_dissertation_abrupt_strong_cost.png",
            "modelNames": ["pc_dqn", "fixed_strong_cost"],
            "scenarioNames": ["abrupt"],
            "targetRegimes": ["strong_cost"],
            "title": "Abrupt shift: balanced to strong cost",
        },
        {
            "outputName": "shift_dissertation_gradual_strong_nutrition.png",
            "modelNames": ["pc_dqn", "fixed_strong_nutrition"],
            "scenarioNames": ["gradual"],
            "targetRegimes": ["strong_nutrition"],
            "title": "Gradual shift: balanced to strong nutrition",
        },
    ]
    for comparison in dissertationComparisons:
        comparisonPath = plotFilteredShifts(
            runPaths,
            modelNames=comparison["modelNames"],
            scenarioNames=comparison["scenarioNames"],
            targetRegimes=comparison["targetRegimes"],
            outputName=comparison["outputName"],
            title=comparison["title"],
            stepFrame=shiftFrame,
        )
        if comparisonPath is not None:
            plotPaths.append(comparisonPath)

    return plotPaths


def _filterShiftFrame(shiftFrame, modelNames=None, regimeNames=None, targetRegimes=None, scenarioNames=None):
    filteredFrame = shiftFrame.copy()
    if modelNames is not None:
        filteredFrame = filteredFrame[filteredFrame["modelName"].isin(modelNames)]
    if regimeNames is not None:
        filteredFrame = filteredFrame[filteredFrame["regimeName"].isin(regimeNames)]
    if targetRegimes is not None:
        filteredFrame = filteredFrame[filteredFrame["targetRegime"].isin(targetRegimes)]
    if scenarioNames is not None:
        filteredFrame = filteredFrame[filteredFrame["scenarioName"].isin(scenarioNames)]
    return filteredFrame


def _plotShiftFrame(shiftFrame, outputPath, title):
    if shiftFrame.empty:
        return None

    plt.figure(figsize=(11, 6))
    frame = _ensureSeedColumn(shiftFrame)
    seedFrame = (
        frame.groupby(["scenarioName", "targetRegime", "modelName", "seed", "step"], dropna=False)["scalarReward"]
        .mean()
        .reset_index()
    )
    meanFrame = (
        seedFrame.groupby(["scenarioName", "targetRegime", "modelName", "step"], dropna=False)["scalarReward"]
        .agg(meanReward="mean", stdReward="std")
        .reset_index()
        .fillna({"stdReward": 0.0})
    )
    for (scenarioName, targetRegime, modelName), groupFrame in meanFrame.groupby(
        ["scenarioName", "targetRegime", "modelName"], dropna=False
    ):
        label = f"{modelName} | {scenarioName}->{targetRegime}"
        groupFrame = groupFrame.sort_values("step")
        xValues = groupFrame["step"].to_numpy(dtype=float)
        meanValues = groupFrame["meanReward"].to_numpy(dtype=float)
        stdValues = groupFrame["stdReward"].to_numpy(dtype=float)
        plt.plot(xValues, meanValues, label=label, linewidth=1.2)
        if np.any(stdValues > 0):
            plt.fill_between(xValues, meanValues - stdValues, meanValues + stdValues, alpha=0.12)
    plt.xlabel("Step in weekly episode")
    plt.ylabel("Mean scalar reward across seeds")
    plt.title(title)
    plt.legend(fontsize=6, ncol=2)
    _saveFigure(outputPath)
    return outputPath


def plotFilteredShifts(
    runPaths,
    modelNames=None,
    regimeNames=None,
    targetRegimes=None,
    scenarioNames=None,
    outputName="shift_filtered.png",
    title="Filtered reward during preference shifts",
    stepFrame=None,
):
    """Plot a filtered shift comparison for cleaner dissertation figures."""
    if stepFrame is None:
        stepFrame = readCsvIfExists(runPaths["logsDir"] / "eval_step_logs.csv")
        if stepFrame.empty:
            return None
        stepFrame = stepFrame[stepFrame["scenarioName"].isin(["abrupt", "gradual"])].copy()

    filteredFrame = _filterShiftFrame(
        stepFrame,
        modelNames=modelNames,
        regimeNames=regimeNames,
        targetRegimes=targetRegimes,
        scenarioNames=scenarioNames,
    )
    outputPath = runPaths["plotsDir"] / outputName
    return _plotShiftFrame(filteredFrame, outputPath, title)


def plotReportShiftComparison(
    runPaths,
    modelNames,
    scenarioName,
    targetRegime,
    outputName,
    title,
    stepFrame=None,
):
    """Create a clean report plot for one shift comparison."""
    if stepFrame is None:
        stepFrame = readCsvIfExists(runPaths["logsDir"] / "eval_step_logs.csv")
    if stepFrame.empty:
        return []

    plotFrame = stepFrame[
        (stepFrame["modelName"].isin(modelNames))
        & (stepFrame["scenarioName"] == scenarioName)
        & (stepFrame["targetRegime"] == targetRegime)
    ].copy()
    if plotFrame.empty:
        return []

    summaryFrame = _stepRewardSummaryBySeed(plotFrame, "scalarReward")
    shiftStep = int(plotFrame["shiftStep"].dropna().iloc[0])

    _setReportStyle()
    plt.figure()
    for modelName, modelFrame in summaryFrame.groupby("modelName", dropna=False):
        modelFrame = modelFrame.sort_values("step")
        xValues = modelFrame["step"].to_numpy(dtype=float)
        meanValues = modelFrame["meanReward"].to_numpy(dtype=float)
        stdValues = modelFrame["stdReward"].to_numpy(dtype=float)
        label = labelModel(modelName)
        plt.plot(xValues, meanValues, linewidth=2.0, label=label)
        if np.any(stdValues > 0):
            plt.fill_between(xValues, meanValues - stdValues, meanValues + stdValues, alpha=0.16)

    if scenarioName == "abrupt":
        plt.axvline(shiftStep, color="black", linestyle="--", linewidth=1.0, label="Preference shift")
    elif scenarioName == "shock":
        shiftEndStep = int(plotFrame["shiftEndStep"].dropna().iloc[0])
        plt.axvspan(shiftStep, shiftEndStep, color="grey", alpha=0.12, label="Shock window")
        plt.axvline(shiftStep, color="black", linestyle="--", linewidth=1.0)
        plt.axvline(shiftEndStep, color="black", linestyle=":", linewidth=1.0)
    else:
        gradualEndStep = int(plotFrame["shiftEndStep"].dropna().iloc[0]) if "shiftEndStep" in plotFrame.columns else int(plotFrame["step"].max())
        plt.axvspan(shiftStep + 0.5, gradualEndStep - 0.5, color="grey", alpha=0.10, label="Transition")

    plt.xlabel("Step in weekly episode")
    plt.ylabel("Scalar reward")
    plt.ylim(0.0, 1.0)
    plt.xticks([0, 5, 10, 15, 20])
    plt.title(title)
    plt.legend(loc="best")
    plt.grid(alpha=0.25)
    return _saveReportFigure(runPaths["plotsDir"] / outputName)


def plotStability(runPaths):
    reportFrame = readCsvIfExists(runPaths["tablesDir"] / "report_shift_stability.csv")
    stabilityColumns = ["sameSlotSwitchRate_mean", "slotActionDriftL1_mean"]
    if reportFrame.empty or any(column not in reportFrame.columns for column in stabilityColumns):
        return None

    stabilityFrame = reportFrame.copy()
    if "modelLabel" not in stabilityFrame.columns:
        stabilityFrame["modelLabel"] = stabilityFrame["modelName"].map(labelModel)
    stabilityFrame = _selectedDissertationScenarios(stabilityFrame)
    stabilityFrame = (
        stabilityFrame.groupby("modelLabel", dropna=False)[
            ["sameSlotSwitchRate_mean", "slotActionDriftL1_mean", "slotActionDriftL1_std"]
        ]
        .mean(numeric_only=True)
        .reset_index()
        .fillna({"slotActionDriftL1_std": 0.0})
    )
    if stabilityFrame.empty:
        return None

    xValues = range(len(stabilityFrame))
    plt.figure(figsize=(10, 6))
    plt.bar(xValues, stabilityFrame["sameSlotSwitchRate_mean"], label="Same-slot switch rate", alpha=0.75)
    plt.errorbar(
        xValues,
        stabilityFrame["slotActionDriftL1_mean"],
        yerr=stabilityFrame["slotActionDriftL1_std"],
        color="black",
        marker="o",
        linewidth=1.2,
        capsize=3,
        label="Slot-action drift L1",
    )
    plt.xticks(list(xValues), stabilityFrame["modelLabel"], rotation=45, ha="right")
    plt.ylabel("Mean metric value")
    plt.title("Policy stability metrics")
    plt.legend(fontsize=8)
    outputPath = runPaths["plotsDir"] / "stability.png"
    _saveFigure(outputPath)
    return outputPath


def plotPareto(runPaths):
    tradeoffFrame = readCsvIfExists(runPaths["tablesDir"] / "objective_tradeoffs.csv")
    flagColumn = "isPairedEmpiricalNonDominated"
    if tradeoffFrame.empty or flagColumn not in tradeoffFrame.columns:
        return None

    plt.figure(figsize=(9, 6))
    for isNonDominated, groupFrame in tradeoffFrame.groupby(flagColumn):
        label = "paired non-dominated" if bool(isNonDominated) else "paired dominated"
        marker = "*" if bool(isNonDominated) else "o"
        plt.scatter(
            groupFrame["totalCostReward"],
            groupFrame["totalNutritionReward"],
            marker=marker,
            alpha=0.75,
            label=label,
        )
    plt.xlabel("Total cost reward")
    plt.ylabel("Total nutrition reward")
    plt.title("Paired empirical non-dominance diagnostic")
    plt.legend(fontsize=8)
    outputPath = runPaths["plotsDir"] / "paired_non_dominance_scatter.png"
    _saveFigure(outputPath)
    return outputPath


def plotReportTradeoffPairwiseFixed(runPaths):
    reportFrame = readCsvIfExists(runPaths["tablesDir"] / "report_fixed_preferences.csv")
    if reportFrame.empty:
        return []
    reportFrame = reportFrame[
        reportFrame["modelName"].str.startswith("fixed_") | (reportFrame["modelName"] == "pc_dqn")
    ].copy()

    _setReportStyle()
    plt.figure()
    for modelLabel, modelFrame in reportFrame.groupby("modelLabel", dropna=False):
        plt.scatter(
            modelFrame["totalCostReward_mean"],
            modelFrame["totalNutritionReward_mean"],
            label=modelLabel,
            alpha=0.78,
            s=46,
        )
    plt.xlabel("Mean total cost reward")
    plt.ylabel("Mean total nutrition reward")
    plt.title("Fixed-preference objective trade-offs")
    plt.legend(loc="best", ncol=2)
    plt.grid(alpha=0.25)
    return _saveReportFigure(runPaths["plotsDir"] / "report_tradeoff_pairwise_fixed")


def plotReportStabilityShiftSummary(runPaths):
    reportFrame = readCsvIfExists(runPaths["tablesDir"] / "report_shift_stability.csv")
    if reportFrame.empty:
        return []

    plotFrame = reportFrame[
        (
            (reportFrame["scenarioName"] == "abrupt")
            & (
                (
                    (reportFrame["targetRegime"] == "strong_cost")
                    & (reportFrame["modelName"].isin(["pc_dqn", "fixed_strong_cost"]))
                )
                | (
                    (reportFrame["targetRegime"] == "strong_nutrition")
                    & (reportFrame["modelName"].isin(["pc_dqn", "fixed_strong_nutrition"]))
                )
            )
        )
        | (
            (reportFrame["scenarioName"] == "gradual")
            & (reportFrame["targetRegime"] == "strong_nutrition")
            & (reportFrame["modelName"].isin(["pc_dqn", "fixed_strong_nutrition"]))
        )
    ].copy()
    if plotFrame.empty:
        return []

    plotFrame["comparisonLabel"] = (
        plotFrame["scenarioName"].str.title()
        + " "
        + plotFrame["targetRegime"].str.replace("_", " ")
        + "\n"
        + plotFrame["modelLabel"]
    )
    _setReportStyle()
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.4), sharex=False)
    xValues = np.arange(len(plotFrame))
    _barWithOptionalErrors(
        axes[0],
        xValues,
        plotFrame["targetWeightedImmediateChange_mean"].fillna(0.0),
        plotFrame.get("targetWeightedImmediateChange_std", pd.Series([0.0] * len(plotFrame))).fillna(0.0),
        alpha=0.76,
    )
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("Immediate change")
    axes[0].set_ylabel("Post-target minus pre-target")
    axes[0].set_xticks(xValues)
    axes[0].set_xticklabels(plotFrame["comparisonLabel"], rotation=35, ha="right")
    axes[0].grid(axis="y", alpha=0.25)

    _barWithOptionalErrors(
        axes[1],
        xValues,
        plotFrame["slotActionDriftL1_mean"].fillna(0.0),
        plotFrame.get("slotActionDriftL1_std", pd.Series([0.0] * len(plotFrame))).fillna(0.0),
        color="black",
        alpha=0.76,
    )
    axes[1].set_title("Slot-action drift L1")
    axes[1].set_ylabel("Distribution distance")
    axes[1].set_xticks(xValues)
    axes[1].set_xticklabels(plotFrame["comparisonLabel"], rotation=35, ha="right")
    axes[1].grid(axis="y", alpha=0.25)

    _barWithOptionalErrors(
        axes[2],
        xValues,
        plotFrame["categoryDriftL1_mean"].fillna(0.0),
        plotFrame.get("categoryDriftL1_std", pd.Series([0.0] * len(plotFrame))).fillna(0.0),
        color="tab:green",
        alpha=0.76,
    )
    axes[2].set_title("Category drift L1")
    axes[2].set_ylabel("Distribution distance")
    axes[2].set_xticks(xValues)
    axes[2].set_xticklabels(plotFrame["comparisonLabel"], rotation=35, ha="right")
    axes[2].grid(axis="y", alpha=0.25)
    fig.suptitle("Shift stability summary")
    return _saveReportFigure(runPaths["plotsDir"] / "report_stability_shift_summary")


def plotReportFixedPerformance(runPaths):
    reportFrame = readCsvIfExists(runPaths["tablesDir"] / "report_fixed_preferences.csv")
    if reportFrame.empty or "totalScalarReward_mean" not in reportFrame.columns:
        return []

    plotFrame = reportFrame.copy()
    plotFrame = plotFrame[plotFrame["modelName"].isin(["pc_dqn", "random_valid", "greedy_immediate"]) | plotFrame["modelName"].str.startswith("fixed_")]
    if plotFrame.empty:
        return []
    _setReportStyle()
    plt.figure(figsize=(9.2, 4.8))
    for modelLabel, modelFrame in plotFrame.groupby("modelLabel", dropna=False):
        modelFrame = modelFrame.sort_values("regimeName")
        yerr = modelFrame["totalScalarReward_std"].fillna(0.0) if "totalScalarReward_std" in modelFrame.columns else None
        plt.errorbar(
            modelFrame["regimeName"],
            modelFrame["totalScalarReward_mean"],
            yerr=yerr,
            marker="o",
            linewidth=1.6,
            capsize=3,
            label=modelLabel,
        )
    plt.ylabel("Mean scalar return")
    plt.xlabel("Fixed evaluation regime")
    plt.title("Fixed-preference performance")
    plt.xticks(rotation=30, ha="right")
    plt.legend(loc="best", ncol=2)
    plt.grid(axis="y", alpha=0.25)
    return _saveReportFigure(runPaths["plotsDir"] / "report_fixed_performance")


def plotReportPcVsBaselines(runPaths):
    comparisonFrame = readCsvIfExists(runPaths["tablesDir"] / "report_pc_comparisons.csv")
    if comparisonFrame.empty or "totalScalarRewardDiff_mean" not in comparisonFrame.columns:
        return []
    plotFrame = comparisonFrame[comparisonFrame["comparisonType"] == "baseline"].copy()
    if plotFrame.empty:
        return []
    plotFrame = _selectedDissertationScenarios(plotFrame)
    plotFrame["scenarioLabel"] = (
        plotFrame["scenarioName"].str.title()
        + "\n"
        + plotFrame["targetRegime"].astype(str).str.replace("_", " ")
    )

    _setReportStyle()
    plt.figure(figsize=(9.0, 4.8))
    xLabels = list(plotFrame[["scenarioId", "scenarioLabel"]].drop_duplicates()["scenarioLabel"])
    xValues = np.arange(len(xLabels))
    barWidth = 0.32
    for comparatorIndex, (comparatorLabel, comparatorFrame) in enumerate(plotFrame.groupby("comparatorLabel", dropna=False)):
        values = [
            float(comparatorFrame[comparatorFrame["scenarioLabel"] == scenarioLabel]["totalScalarRewardDiff_mean"].mean())
            for scenarioLabel in xLabels
        ]
        errors = [
            float(comparatorFrame[comparatorFrame["scenarioLabel"] == scenarioLabel]["totalScalarRewardDiff_std"].fillna(0.0).mean())
            if "totalScalarRewardDiff_std" in comparatorFrame.columns
            else 0.0
            for scenarioLabel in xLabels
        ]
        plt.bar(
            xValues + (comparatorIndex - 0.5) * barWidth,
            values,
            yerr=errors,
            error_kw={"elinewidth": 0.8, "capsize": 2.5, "capthick": 0.8},
            width=barWidth,
            label=f"PC-DQN - {comparatorLabel}",
        )
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xticks(xValues, xLabels, rotation=25, ha="right")
    plt.ylabel("Mean scalar-return difference")
    plt.title("PC-DQN versus non-learning baselines")
    plt.legend(loc="best")
    plt.grid(axis="y", alpha=0.25)
    return _saveReportFigure(runPaths["plotsDir"] / "report_pc_vs_baselines")


def plotReportPairedNonDominance(runPaths):
    dominanceFrame = readCsvIfExists(runPaths["tablesDir"] / "report_paired_non_dominance_by_scenario_type.csv")
    if dominanceFrame.empty or "pairedEmpiricalNonDominatedShare_mean" not in dominanceFrame.columns:
        return []

    _setReportStyle()
    plt.figure(figsize=(8.2, 4.6))
    xLabels = sorted(dominanceFrame["scenarioGroup"].unique())
    xValues = np.arange(len(xLabels))
    barWidth = 0.16
    modelLabels = list(dominanceFrame["modelLabel"].dropna().unique())
    for modelIndex, modelLabel in enumerate(modelLabels):
        modelFrame = dominanceFrame[dominanceFrame["modelLabel"] == modelLabel]
        values = [
            float(modelFrame[modelFrame["scenarioGroup"] == scenarioGroup]["pairedEmpiricalNonDominatedShare_mean"].mean())
            for scenarioGroup in xLabels
        ]
        errors = [
            float(modelFrame[modelFrame["scenarioGroup"] == scenarioGroup]["pairedEmpiricalNonDominatedShare_std"].fillna(0.0).mean())
            if "pairedEmpiricalNonDominatedShare_std" in modelFrame.columns
            else 0.0
            for scenarioGroup in xLabels
        ]
        offset = (modelIndex - (len(modelLabels) - 1) / 2.0) * barWidth
        plt.bar(
            xValues + offset,
            values,
            yerr=errors,
            error_kw={"elinewidth": 0.8, "capsize": 2.0, "capthick": 0.8},
            width=barWidth,
            label=modelLabel,
            alpha=0.82,
        )
    plt.xticks(xValues, [label.title() for label in xLabels])
    plt.ylabel("Paired empirical non-dominated share")
    plt.ylim(0.0, 1.0)
    plt.title("Paired empirical non-dominance")
    plt.legend(loc="best", ncol=2)
    plt.grid(axis="y", alpha=0.25)
    return _saveReportFigure(runPaths["plotsDir"] / "report_paired_non_dominance")


def plotReportParetoDiagnostic(runPaths):
    return plotReportPairedNonDominance(runPaths)


def plotReportParetoMeanObjectives(runPaths):
    return []


def plotReportObjectiveBars(runPaths):
    return []


def plotReportGradualTransitionProfile(runPaths):
    transitionFrame = readCsvIfExists(runPaths["tablesDir"] / "report_gradual_transition_profile.csv")
    if transitionFrame.empty or "transitionTargetRescoredReward_mean" not in transitionFrame.columns:
        return []

    plotFrame = transitionFrame[
        (transitionFrame["targetRegime"] == "strong_nutrition")
        & (transitionFrame["modelName"].isin(["pc_dqn", "fixed_strong_nutrition"]))
    ].copy()
    if plotFrame.empty:
        plotFrame = transitionFrame.copy()

    _setReportStyle()
    plt.figure(figsize=(7.8, 4.6))
    for modelLabel, modelFrame in plotFrame.groupby("modelLabel", dropna=False):
        modelFrame = modelFrame.sort_values("step")
        xValues = modelFrame["step"].to_numpy(dtype=float)
        meanValues = modelFrame["transitionTargetRescoredReward_mean"].to_numpy(dtype=float)
        stdValues = (
            modelFrame["transitionTargetRescoredReward_std"].fillna(0.0).to_numpy(dtype=float)
            if "transitionTargetRescoredReward_std" in modelFrame.columns
            else np.zeros(len(modelFrame), dtype=float)
        )
        plt.plot(xValues, meanValues, marker="o", linewidth=1.8, label=modelLabel)
        if np.any(stdValues > 0):
            plt.fill_between(xValues, meanValues - stdValues, meanValues + stdValues, alpha=0.16)

    plt.xlabel("Gradual-transition step")
    plt.ylabel("Target-rescored reward")
    plt.title("Gradual transition profile")
    plt.xticks(sorted(plotFrame["step"].unique()))
    plt.ylim(0.0, 1.0)
    plt.legend(loc="best")
    plt.grid(axis="y", alpha=0.25)
    return _saveReportFigure(runPaths["plotsDir"] / "report_gradual_transition_profile")


def plotReportFixedObjectiveResponse(runPaths):
    """Plot PC-DQN cost, nutrition, and waste returns across fixed regimes."""
    reportFrame = readCsvIfExists(runPaths["tablesDir"] / "report_fixed_preferences.csv")
    if reportFrame.empty:
        return []

    plotFrame = reportFrame[reportFrame["modelName"] == "pc_dqn"].copy()
    if plotFrame.empty:
        return []
    plotFrame["_order"] = plotFrame["regimeName"].map(lambda value: orderIndex(value, FIXED_REGIME_ORDER))
    plotFrame = plotFrame.sort_values("_order")

    _setReportStyle()
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.5), sharex=True)
    metricSpecs = [
        ("totalCostReward", "Cost return"),
        ("totalNutritionReward", "Nutrition return"),
        ("totalWasteReward", "Waste return"),
    ]
    xValues = np.arange(len(plotFrame))
    xLabels = [labelRegime(value) for value in plotFrame["regimeName"]]
    for panelIndex, (axis, (metricName, title)) in enumerate(zip(axes, metricSpecs)):
        means = plotFrame[f"{metricName}_mean"].to_numpy(dtype=float)
        stds = plotFrame.get(f"{metricName}_std", pd.Series(np.zeros(len(plotFrame)))).fillna(0.0).to_numpy(dtype=float)
        axis.errorbar(xValues, means, yerr=stds, marker="o", linewidth=1.8, capsize=3)
        axis.set_title(f"{chr(65 + panelIndex)}. {title}")
        axis.set_xticks(xValues)
        axis.set_xticklabels(xLabels, rotation=35, ha="right")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean total objective return")
    fig.suptitle("PC-DQN fixed-preference objective response")
    return _saveReportFigure(runPaths["plotsDir"] / "report_fixed_objective_response")


def _plotTrajectoryWithBand(axis, modelFrame, metricName, label, minStep=None):
    modelFrame = modelFrame.sort_values("step")
    if minStep is not None:
        modelFrame = modelFrame[modelFrame["step"] >= minStep]
    if modelFrame.empty:
        return
    xValues = modelFrame["step"].to_numpy(dtype=float)
    meanValues = modelFrame[f"{metricName}_mean"].to_numpy(dtype=float)
    stdValues = modelFrame.get(f"{metricName}_std", pd.Series(np.zeros(len(modelFrame)))).fillna(0.0).to_numpy(dtype=float)
    line = axis.plot(xValues, meanValues, linewidth=1.9, label=label)[0]
    if np.any(stdValues > 0):
        axis.fill_between(xValues, meanValues - stdValues, meanValues + stdValues, alpha=0.15, color=line.get_color())


def plotReportAbruptTargetRescored(runPaths):
    """Plot full-episode abrupt trajectories under a constant final-target utility."""
    trajectoryFrame = readCsvIfExists(runPaths["tablesDir"] / "report_shift_trajectory_profile.csv")
    if trajectoryFrame.empty or "targetRescoredReward_mean" not in trajectoryFrame.columns:
        return []

    _setReportStyle()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.5), sharex=True, sharey=True)
    for panelIndex, (axis, targetRegime) in enumerate(zip(axes, TARGET_ORDER)):
        scenarioFrame = trajectoryFrame[
            (trajectoryFrame["scenarioName"] == "abrupt")
            & (trajectoryFrame["targetRegime"] == targetRegime)
        ].copy()
        if scenarioFrame.empty:
            continue
        shiftStep = int(scenarioFrame["shiftStep"].dropna().iloc[0])
        specialistName = f"fixed_{targetRegime}"
        pcFrame = scenarioFrame[scenarioFrame["modelName"] == "pc_dqn"]
        specialistFrame = scenarioFrame[scenarioFrame["modelName"] == specialistName]
        _plotTrajectoryWithBand(axis, pcFrame, "targetRescoredReward", "PC-DQN")
        _plotTrajectoryWithBand(axis, specialistFrame, "targetRescoredReward", labelModel(specialistName), minStep=shiftStep)
        axis.axvline(shiftStep - 0.5, linestyle="--", linewidth=1.0)
        axis.set_title(f"{chr(65 + panelIndex)}. Strong {targetRegime.replace('strong_', '').title()}")
        axis.set_xticks([0, 5, 10, 15, 20])
        axis.set_ylim(0.0, 1.0)
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    axes[0].set_ylabel("Final-target-rescored reward")
    axes[1].set_xlabel("Step in weekly episode")
    fig.suptitle("Abrupt preference shifts: target-rescored response")
    return _saveReportFigure(runPaths["plotsDir"] / "report_abrupt_target_rescored")


def plotReportGradualTargetResponse(runPaths):
    """Plot gradual full-episode target response and transition objective profiles."""
    trajectoryFrame = readCsvIfExists(runPaths["tablesDir"] / "report_shift_trajectory_profile.csv")
    transitionFrame = readCsvIfExists(runPaths["tablesDir"] / "report_gradual_transition_profile.csv")
    if trajectoryFrame.empty or transitionFrame.empty:
        return []

    _setReportStyle()
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 11.0), sharex=False)
    for rowIndex, targetRegime in enumerate(TARGET_ORDER):
        fullAxis = axes[rowIndex, 0]
        transitionAxis = axes[rowIndex, 1]
        fullFrame = trajectoryFrame[
            (trajectoryFrame["scenarioName"] == "gradual")
            & (trajectoryFrame["targetRegime"] == targetRegime)
        ].copy()
        if not fullFrame.empty:
            shiftStep = int(fullFrame["shiftStep"].dropna().iloc[0])
            shiftEndStep = int(fullFrame["shiftEndStep"].dropna().iloc[0])
            specialistName = f"fixed_{targetRegime}"
            _plotTrajectoryWithBand(
                fullAxis,
                fullFrame[fullFrame["modelName"] == "pc_dqn"],
                "targetRescoredReward",
                "PC-DQN",
            )
            _plotTrajectoryWithBand(
                fullAxis,
                fullFrame[fullFrame["modelName"] == specialistName],
                "targetRescoredReward",
                labelModel(specialistName),
                minStep=shiftEndStep,
            )
            fullAxis.axvspan(shiftStep + 0.5, shiftEndStep - 0.5, alpha=0.10)
            fullAxis.axvline(shiftEndStep - 0.5, linestyle="--", linewidth=1.0)
            fullAxis.set_xticks([0, 5, 10, 15, 20])
            fullAxis.set_ylim(0.0, 1.0)
            fullAxis.grid(alpha=0.25)
            fullAxis.legend(loc="best")

        targetTransition = transitionFrame[
            (transitionFrame["targetRegime"] == targetRegime)
            & (transitionFrame["modelName"] == "pc_dqn")
        ].copy()
        if not targetTransition.empty:
            targetTransition = targetTransition.sort_values("step")
            seriesSpecs = [
                ("transitionCostReward", "Cost"),
                ("transitionNutritionReward", "Nutrition"),
                ("transitionWasteReward", "Waste"),
                ("transitionTargetRescoredReward", "Target-rescored"),
            ]
            targetLineColor = None
            for metricName, label in seriesSpecs:
                line = transitionAxis.plot(
                    targetTransition["step"],
                    targetTransition[f"{metricName}_mean"],
                    marker="o",
                    linewidth=1.5,
                    label=label,
                )[0]
                if metricName == "transitionTargetRescoredReward":
                    targetLineColor = line.get_color()
            if "transitionTargetRescoredReward_std" in targetTransition.columns:
                xValues = targetTransition["step"].to_numpy(dtype=float)
                meanValues = targetTransition["transitionTargetRescoredReward_mean"].to_numpy(dtype=float)
                stdValues = targetTransition["transitionTargetRescoredReward_std"].fillna(0.0).to_numpy(dtype=float)
                transitionAxis.fill_between(
                    xValues,
                    meanValues - stdValues,
                    meanValues + stdValues,
                    alpha=0.12,
                    color=targetLineColor,
                )
            transitionAxis.set_xticks(sorted(targetTransition["step"].unique()))
            transitionAxis.set_ylim(0.0, 1.0)
            transitionAxis.grid(alpha=0.25)
            transitionAxis.legend(loc="best", ncol=2)

        targetLabel = targetRegime.replace("strong_", "").title()
        fullAxis.set_title(f"{chr(65 + rowIndex * 2)}. Strong {targetLabel}: full episode")
        transitionAxis.set_title(f"{chr(66 + rowIndex * 2)}. Strong {targetLabel}: transition")
        fullAxis.set_ylabel("Target-rescored reward")
        transitionAxis.set_ylabel("Mean step reward")
    axes[-1, 0].set_xlabel("Step in weekly episode")
    axes[-1, 1].set_xlabel("Gradual-transition step")
    fig.suptitle("Gradual preference shifts: full response and transition profile")
    return _saveReportFigure(runPaths["plotsDir"] / "report_gradual_target_response")


def plotReportMultidimensionalShiftProfile(runPaths):
    """Plot four complementary PC-DQN shift metrics across all six shift scenarios."""
    reportFrame = readCsvIfExists(runPaths["tablesDir"] / "report_shift_pc_main.csv")
    if reportFrame.empty:
        return []

    _setReportStyle()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), sharex=True)
    axes = axes.flatten()
    metricSpecs = [
        ("targetWeightedImmediateChange", "Immediate target-weighted change", True),
        ("slotActionDriftExcessOverFixedTemporal", "Excess slot-action drift L1", True),
        ("targetWeightedDeficitArea", "Target-weighted deficit area", False),
        ("postTargetSpecialistGapMean", "Post-target specialist gap", True),
    ]
    xValues = np.arange(len(reportFrame))
    xLabels = [
        f"{'Abrupt' if row['scenarioName'] == 'abrupt' else 'Gradual'}\n{row['targetRegime'].replace('strong_', '').title()}"
        for _, row in reportFrame.iterrows()
    ]
    for panelIndex, (axis, (metricName, title, addZeroLine)) in enumerate(zip(axes, metricSpecs)):
        means = reportFrame[f"{metricName}_mean"].fillna(0.0).to_numpy(dtype=float)
        stds = reportFrame.get(f"{metricName}_std", pd.Series(np.zeros(len(reportFrame)))).fillna(0.0).to_numpy(dtype=float)
        _barWithOptionalErrors(axis, xValues, means, stds, alpha=0.80)
        if addZeroLine:
            axis.axhline(0.0, linewidth=0.8)
        axis.set_title(f"{chr(65 + panelIndex)}. {title}")
        axis.set_xticks(xValues)
        axis.set_xticklabels(xLabels, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("PC-DQN multidimensional response to preference shifts")
    return _saveReportFigure(runPaths["plotsDir"] / "report_multidimensional_shift_profile")


def plotReportPairedNonDominanceHeatmap(runPaths):
    """Plot scenario-level paired empirical non-dominance without scenario collapsing."""
    dominanceFrame = readCsvIfExists(runPaths["tablesDir"] / "report_paired_non_dominance.csv")
    if dominanceFrame.empty or "pairedEmpiricalNonDominatedShare_mean" not in dominanceFrame.columns:
        return []

    modelNames = [model for model in MODEL_ORDER if model in set(dominanceFrame["modelName"].astype(str))]
    scenarioIds = [scenario for scenario in SCENARIO_ORDER if scenario in set(dominanceFrame["scenarioId"].astype(str))]
    pivotFrame = dominanceFrame.pivot(index="modelName", columns="scenarioId", values="pairedEmpiricalNonDominatedShare_mean")
    pivotFrame = pivotFrame.reindex(index=modelNames, columns=scenarioIds)
    if pivotFrame.empty:
        return []

    _setReportStyle()
    fig, axis = plt.subplots(figsize=(13.0, 5.3))
    image = axis.imshow(pivotFrame.to_numpy(dtype=float), aspect="auto", vmin=0.0, vmax=1.0)
    axis.set_yticks(np.arange(len(modelNames)))
    axis.set_yticklabels([labelModel(modelName) for modelName in modelNames])
    axis.set_xticks(np.arange(len(scenarioIds)))
    axis.set_xticklabels(
        [
            scenarioId.replace("fixed_", "").replace("abrupt_balanced_to_", "A->").replace("gradual_balanced_to_", "G->").replace("strong_", "S ").replace("mild_", "M ").replace("_", " ").title()
            for scenarioId in scenarioIds
        ],
        rotation=45,
        ha="right",
    )
    for rowIndex in range(len(modelNames)):
        for columnIndex in range(len(scenarioIds)):
            value = pivotFrame.iloc[rowIndex, columnIndex]
            if pd.notna(value):
                axis.text(columnIndex, rowIndex, f"{value:.2f}", ha="center", va="center", fontsize=7)
    if len(scenarioIds) >= 10:
        axis.axvline(6.5, linewidth=1.0)
        axis.axvline(9.5, linewidth=1.0)
        axis.text(3.0, -0.68, "Fixed", ha="center", va="center")
        axis.text(8.0, -0.68, "Abrupt", ha="center", va="center")
        axis.text(11.0, -0.68, "Gradual", ha="center", va="center")
    axis.set_title("Paired empirical non-dominated share by policy and scenario", pad=48)
    colorbar = fig.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    colorbar.set_label("Empirical non-dominated share")
    return _saveReportFigure(runPaths["plotsDir"] / "report_paired_non_dominance_heatmap")


def makeReportPlots(runPaths):
    """Generate only the final dissertation-main report figures."""
    plotPaths = []
    plotPaths.extend(plotReportFixedObjectiveResponse(runPaths))
    plotPaths.extend(plotReportAbruptTargetRescored(runPaths))
    plotPaths.extend(plotReportGradualTargetResponse(runPaths))
    plotPaths.extend(plotReportMultidimensionalShiftProfile(runPaths))
    plotPaths.extend(plotReportPairedNonDominanceHeatmap(runPaths))
    return plotPaths


def makeAllPlots(runPaths):
    return makeReportPlots(runPaths)
