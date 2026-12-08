import pandas as pd


REPORT_MODEL_LABELS = {
    "pc_dqn": "PC-DQN",
    "random_valid": "Random",
    "greedy_immediate": "Greedy",
}

FIXED_REGIME_ORDER = [
    "balanced",
    "mild_cost",
    "strong_cost",
    "mild_nutrition",
    "strong_nutrition",
    "mild_waste",
    "strong_waste",
]

TARGET_ORDER = [
    "strong_cost",
    "strong_nutrition",
    "strong_waste",
]

SHIFT_SCENARIO_ORDER = [
    "abrupt_balanced_to_strong_cost",
    "abrupt_balanced_to_strong_nutrition",
    "abrupt_balanced_to_strong_waste",
    "gradual_balanced_to_strong_cost",
    "gradual_balanced_to_strong_nutrition",
    "gradual_balanced_to_strong_waste",
]

SCENARIO_ORDER = [
    "fixed_balanced",
    "fixed_mild_cost",
    "fixed_strong_cost",
    "fixed_mild_nutrition",
    "fixed_strong_nutrition",
    "fixed_mild_waste",
    "fixed_strong_waste",
    *SHIFT_SCENARIO_ORDER,
]

MODEL_ORDER = [
    "pc_dqn",
    "fixed_balanced",
    "fixed_strong_cost",
    "fixed_strong_nutrition",
    "fixed_strong_waste",
    "greedy_immediate",
    "random_valid",
]


def labelRegime(regimeName):
    """Human-readable label for a preference regime identifier."""
    return str(regimeName).replace("_", " ").title()


def labelScenario(scenarioId, scenarioName=None, targetRegime=None):
    """Human-readable scenario label used consistently across report outputs."""
    scenarioId = str(scenarioId)
    if scenarioId.startswith("fixed_"):
        return labelRegime(scenarioId.replace("fixed_", "", 1))

    scenarioName = str(scenarioName or "")
    targetRegime = str(targetRegime or "")
    if scenarioName in {"abrupt", "gradual"} and targetRegime not in {"", "none", "nan"}:
        return f"{scenarioName.title()} -> {labelRegime(targetRegime)}"

    return scenarioId.replace("_", " ").title()


def orderIndex(value, orderedValues):
    """Return a stable sort index while placing unexpected values at the end."""
    value = str(value)
    try:
        return orderedValues.index(value)
    except ValueError:
        return len(orderedValues)


def labelModel(modelName):
    """Short, report-friendly label for internal model identifiers."""
    modelName = str(modelName)
    if modelName in REPORT_MODEL_LABELS:
        return REPORT_MODEL_LABELS[modelName]
    if modelName.startswith("fixed_"):
        regimeLabel = labelRegime(modelName.replace("fixed_", ""))
        return f"Fixed ({regimeLabel})"
    return modelName.replace("_", " ")


def makeModelLabelTable(modelNames):
    uniqueNames = sorted({str(modelName) for modelName in modelNames}, key=lambda value: orderIndex(value, MODEL_ORDER))
    return pd.DataFrame(
        [
            {
                "modelName": modelName,
                "modelLabel": labelModel(modelName),
            }
            for modelName in uniqueNames
        ]
    )


def formatMeanStd(meanValue, stdValue):
    """ASCII-safe mean/std text for Markdown report tables."""
    if pd.isna(meanValue):
        return ""
    if pd.isna(stdValue):
        stdValue = 0.0
    return f"{meanValue:.3f} +/- {stdValue:.3f}"


def formatMarkdownValue(value):
    """Round Markdown table numbers while keeping CSV outputs full precision."""
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)
