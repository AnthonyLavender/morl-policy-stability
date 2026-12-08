from pathlib import Path
import argparse
import sys

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot))

from src.envs.mealCatalogue import loadMealCatalogue
from src.experiments.aggregate import aggregateRun
from src.experiments.evaluate import buildEvaluationScenarios, evaluateModels
from src.utils.config import loadConfig, loadConfigForExistingRun
from src.utils.integrity import writeIntegrityManifest
from src.utils.logging import getLatestRunId, makeExistingRunPaths, readCsvIfExists, writeRunManifest


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained DQNs and baselines.")
    parser.add_argument("--config", default="configs/final_v2.yaml", help="Config path relative to project root.")
    parser.add_argument("--run-id", default=None, help="Existing run id. Defaults to latest run.")
    args = parser.parse_args()

    cliConfig = loadConfig(args.config)
    runId = args.run_id or getLatestRunId(cliConfig)
    config = loadConfigForExistingRun(args.config, runId=runId)
    runPaths = makeExistingRunPaths(config, runId)

    cataloguePath = runPaths["logsDir"] / "meal_catalogue.csv"
    if cataloguePath.exists():
        catalogueFrame = loadMealCatalogue(cataloguePath)
    else:
        raise FileNotFoundError(f"Existing-run evaluation requires stored meal catalogue: {cataloguePath}")

    evaluateModels(config, runPaths, catalogueFrame, includeDqn=True)
    checkpointFrame = readCsvIfExists(runPaths["checkpointsDir"] / "model_manifest.csv")
    baselineCount = 2 * len(config.get("seeds", [])) if config["evaluation"].get("includeBaselines", True) else 0
    writeRunManifest(
        config,
        runPaths,
        args.config,
        scenarioCount=len(buildEvaluationScenarios(config)),
        modelCount=len(checkpointFrame) + baselineCount,
    )
    aggregateRun(config, runPaths)
    writeIntegrityManifest(runPaths)
    print(f"Evaluation complete. runId={runId}")
    print(f"Tables: {runPaths['tablesDir']}")


if __name__ == "__main__":
    main()
