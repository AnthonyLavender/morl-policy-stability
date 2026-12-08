import numpy as np


def nonDominatedMask(objectivePoints):
    """Return True for rows that are not dominated on all objectives.

    All objectives are higher-is-better, matching the reward design.
    """
    points = np.asarray(objectivePoints, dtype=float)
    if len(points) == 0:
        return np.asarray([], dtype=bool)

    isNonDominated = np.ones(len(points), dtype=bool)
    for pointIndex, point in enumerate(points):
        if not isNonDominated[pointIndex]:
            continue
        for otherIndex, otherPoint in enumerate(points):
            if pointIndex == otherIndex:
                continue
            dominates = np.all(otherPoint >= point) and np.any(otherPoint > point)
            if dominates:
                isNonDominated[pointIndex] = False
                break
    return isNonDominated


def addPairedEmpiricalNonDominanceColumns(summaryFrame):
    """Mark non-dominated policies only within matched evaluation initialisations."""
    if summaryFrame.empty:
        summaryFrame["isPairedEmpiricalNonDominated"] = []
        return summaryFrame

    objectiveColumns = ["totalCostReward", "totalNutritionReward", "totalWasteReward"]
    summaryFrame = summaryFrame.copy()
    summaryFrame["isPairedEmpiricalNonDominated"] = False

    groupColumns = [
        column
        for column in ["scenarioId", "seed", "evalEpisodeId", "evalEnvSeed"]
        if column in summaryFrame.columns
    ]
    if len(groupColumns) < 4:
        groupColumns = [
            column
            for column in ["scenarioId", "seed", "episode"]
            if column in summaryFrame.columns
        ]
    if not groupColumns:
        groupColumns = ["scenarioName"]

    for _, groupIndex in summaryFrame.groupby(groupColumns).groups.items():
        groupFrame = summaryFrame.loc[groupIndex]
        mask = nonDominatedMask(groupFrame[objectiveColumns].to_numpy())
        summaryFrame.loc[groupIndex, "isPairedEmpiricalNonDominated"] = mask
    return summaryFrame


def addParetoColumns(summaryFrame):
    """Backward-compatible alias for paired empirical non-dominance."""
    return addPairedEmpiricalNonDominanceColumns(summaryFrame)
