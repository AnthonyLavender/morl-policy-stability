from pathlib import Path
import argparse
import os
import sys

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot))

# Keep Matplotlib's cache inside the project so the script also behaves cleanly
# on managed machines where the default user cache may not be writable.
matplotlibCacheDir = projectRoot / "outputs" / "matplotlib-cache"
matplotlibCacheDir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlibCacheDir))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.envs.mealPlanningEnv import makeAbruptWeightSchedule, makeGradualWeightSchedule
from src.utils.config import getEpisodeStepCount, loadConfig


OBJECTIVE_LABELS = ["Cost", "Nutrition", "Waste"]


def _getRegimeWeights(config, regimeName):
    preferenceRegimes = config.get("preferenceRegimes", {})
    if regimeName not in preferenceRegimes:
        availableRegimes = ", ".join(sorted(preferenceRegimes))
        raise ValueError(
            f"Unknown preference regime '{regimeName}'. Available regimes: {availableRegimes}"
        )

    weights = np.asarray(preferenceRegimes[regimeName], dtype=np.float32)
    if weights.shape != (3,):
        raise ValueError(f"Preference regime '{regimeName}' must contain exactly three weights.")
    return weights


def _scheduleArray(schedule):
    """Convert the environment schedule into one simple steps-by-objectives array."""
    return np.asarray(schedule, dtype=np.float32)


def _labelRegime(regimeName):
    return regimeName.replace("_", " ").title()


def _setFigureStyle():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.figsize": (10.5, 4.2),
        }
    )


def _plotSchedule(axis, steps, scheduleFrame, title):
    for objectiveIndex, objectiveLabel in enumerate(OBJECTIVE_LABELS):
        axis.plot(
            steps,
            scheduleFrame[:, objectiveIndex],
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            label=objectiveLabel,
        )

    axis.set_title(title)
    axis.set_xlabel("Step in weekly episode")
    axis.set_ylim(0.0, 0.9)
    axis.set_xticks([0, 5, 10, 15, 20])
    axis.grid(alpha=0.25)


def makePreferenceScheduleFigure(config, sourceRegime="balanced", targetRegime="strong_nutrition"):
    nSteps = getEpisodeStepCount(config)
    evaluationConfig = config.get("evaluation", {})

    abruptShiftStep = int(evaluationConfig.get("abruptShiftStep", 11))
    gradualStartStep = int(evaluationConfig.get("gradualStartStep", 7))
    gradualEndStep = int(evaluationConfig.get("gradualEndStep", 14))

    sourceWeights = _getRegimeWeights(config, sourceRegime)
    targetWeights = _getRegimeWeights(config, targetRegime)

    abruptSchedule = _scheduleArray(
        makeAbruptWeightSchedule(
            sourceWeights,
            targetWeights,
            shiftStep=abruptShiftStep,
            nSteps=nSteps,
        )
    )
    gradualSchedule = _scheduleArray(
        makeGradualWeightSchedule(
            sourceWeights,
            targetWeights,
            startStep=gradualStartStep,
            endStep=gradualEndStep,
            nSteps=nSteps,
        )
    )

    steps = np.arange(nSteps)
    _setFigureStyle()
    figure, axes = plt.subplots(1, 2, sharey=True)

    _plotSchedule(axes[0], steps, abruptSchedule, "A. Abrupt shift")
    axes[0].axvline(abruptShiftStep, linestyle="--", linewidth=1.2)
    axes[0].set_ylabel("Preference weight")
    axes[0].text(
        abruptShiftStep + 0.25,
        0.04,
        "Target active",
        rotation=90,
        va="bottom",
        fontsize=8,
    )

    _plotSchedule(axes[1], steps, gradualSchedule, "B. Gradual shift")
    # The shaded area is the genuine interpolation window: steps 8-13.
    axes[1].axvspan(gradualStartStep + 0.5, gradualEndStep - 0.5, alpha=0.12)
    axes[1].axvline(gradualEndStep, linestyle="--", linewidth=1.2)
    axes[1].text(
        (gradualStartStep + gradualEndStep) / 2,
        0.04,
        "Transition",
        ha="center",
        fontsize=8,
    )

    figure.suptitle(
        f"Preference-weight shift schedules: {_labelRegime(sourceRegime)} to {_labelRegime(targetRegime)}"
    )

    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0.0, 0.09, 1.0, 0.92))
    return figure


def savePreferenceScheduleFigure(figure, outputStem):
    outputStem = Path(outputStem)
    outputStem.parent.mkdir(parents=True, exist_ok=True)

    pngPath = outputStem.with_suffix(".png")
    pdfPath = outputStem.with_suffix(".pdf")
    figure.savefig(pngPath, dpi=300, bbox_inches="tight")
    figure.savefig(pdfPath, bbox_inches="tight")
    plt.close(figure)
    return pngPath, pdfPath


def main():
    parser = argparse.ArgumentParser(
        description="Create the dissertation preference-shift schedule schematic from config."
    )
    parser.add_argument(
        "--config",
        default="configs/final_v2.yaml",
        help="Config path relative to project root.",
    )
    parser.add_argument(
        "--source-regime",
        default="balanced",
        help="Starting preference regime.",
    )
    parser.add_argument(
        "--target-regime",
        default="strong_nutrition",
        help="Target preference regime used for the illustration.",
    )
    parser.add_argument(
        "--output",
        default="outputs/plots/methodology/figure_3_1_preference_shift_schedules",
        help="Output path stem relative to project root. PNG and PDF are created.",
    )
    args = parser.parse_args()

    config = loadConfig(args.config)
    outputStem = Path(args.output)
    if not outputStem.is_absolute():
        outputStem = projectRoot / outputStem

    figure = makePreferenceScheduleFigure(
        config,
        sourceRegime=args.source_regime,
        targetRegime=args.target_regime,
    )
    pngPath, pdfPath = savePreferenceScheduleFigure(figure, outputStem)

    print(f"Created preference schedule figure: {pngPath}")
    print(f"Created preference schedule figure: {pdfPath}")


if __name__ == "__main__":
    main()
