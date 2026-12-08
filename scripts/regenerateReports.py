from pathlib import Path
import argparse
import sys

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot))

from src.experiments.aggregate import aggregateRun
from src.plotting.plots import makeAllPlots
from src.utils.config import loadConfig, loadConfigForExistingRun
from src.utils.integrity import writeIntegrityManifest
from src.utils.logging import getLatestRunId, makeExistingRunPaths


def main():
    parser = argparse.ArgumentParser(description="Regenerate derived tables, figures, and hashes from existing logs.")
    parser.add_argument("--config", default="configs/final_v2.yaml", help="Config path relative to project root.")
    parser.add_argument("--run-id", default=None, help="Existing run id. Defaults to latest run.")
    args = parser.parse_args()

    cliConfig = loadConfig(args.config)
    runId = args.run_id or getLatestRunId(cliConfig)
    config = loadConfigForExistingRun(args.config, runId=runId)
    runPaths = makeExistingRunPaths(config, runId)

    aggregateRun(config, runPaths)
    plotPaths = makeAllPlots(runPaths)
    integrityPath = writeIntegrityManifest(runPaths)

    print(f"Regenerated derived artifacts for runId={runId}")
    print(f"Plots created: {len(plotPaths)}")
    print(f"Integrity manifest: {integrityPath}")


if __name__ == "__main__":
    main()
