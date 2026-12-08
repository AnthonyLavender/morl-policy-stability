from pathlib import Path
import argparse
import sys

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot))

from src.envs.mealCatalogue import generateMealCatalogue, getCatalogueStats, saveMealCatalogue
from src.experiments.aggregate import aggregateRun
from src.experiments.evaluate import buildEvaluationScenarios, evaluateModels
from src.experiments.train import trainModels
from src.plotting.plots import makeAllPlots
from src.utils.config import loadConfig
from src.utils.integrity import writeIntegrityManifest
from src.utils.logging import makeRunPaths, writeJson, writeRunManifest


def _evaluatedModelCount(config, checkpointRows):
    baselineCount = 2 * len(config.get("seeds", [])) if config["evaluation"].get("includeBaselines", True) else 0
    return len(checkpointRows) + baselineCount


def main():
    parser = argparse.ArgumentParser(description="Train, evaluate, aggregate, and plot the research pipeline.")
    parser.add_argument("--config", default="configs/final_v2.yaml", help="Config path relative to project root.")
    args = parser.parse_args()

    config = loadConfig(args.config)
    runPaths = makeRunPaths(config)

    catalogueFrame = generateMealCatalogue(config["catalogue"], seed=config["catalogue"].get("seed", 42))
    saveMealCatalogue(catalogueFrame, runPaths["logsDir"] / "meal_catalogue.csv")
    writeJson(runPaths["logsDir"] / "catalogue_stats.json", getCatalogueStats(catalogueFrame))

    checkpointRows = trainModels(config, runPaths, catalogueFrame)
    writeRunManifest(
        config,
        runPaths,
        args.config,
        scenarioCount=len(buildEvaluationScenarios(config)),
        modelCount=_evaluatedModelCount(config, checkpointRows),
    )
    evaluateModels(config, runPaths, catalogueFrame, includeDqn=True)
    aggregateRun(config, runPaths)
    plotPaths = makeAllPlots(runPaths)
    writeIntegrityManifest(runPaths)

    print(f"Research run complete. runId={runPaths['runId']}")
    print(f"Logs: {runPaths['logsDir']}")
    print(f"Tables: {runPaths['tablesDir']}")
    print(f"Plots created: {len(plotPaths)}")


if __name__ == "__main__":
    main()
