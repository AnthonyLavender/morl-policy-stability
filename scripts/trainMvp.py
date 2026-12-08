from pathlib import Path
import argparse
import sys

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot))

from src.envs.mealCatalogue import generateMealCatalogue, getCatalogueStats, saveMealCatalogue
from src.experiments.evaluate import buildEvaluationScenarios
from src.experiments.train import trainModels
from src.utils.config import loadConfig
from src.utils.logging import makeRunPaths, writeJson, writeRunManifest


def main():
    parser = argparse.ArgumentParser(description="Train MORL policy-stability DQN models.")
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
        modelCount=len(checkpointRows),
    )
    print(f"Training complete. runId={runPaths['runId']}")
    print(f"Checkpoints: {runPaths['checkpointsDir']}")


if __name__ == "__main__":
    main()
