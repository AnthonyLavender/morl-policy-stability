from pathlib import Path
import argparse
import sys

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot))

from src.utils.config import loadConfig, loadConfigForExistingRun
from src.utils.integrity import writeIntegrityManifest
from src.utils.logging import getLatestRunId, makeExistingRunPaths


def main():
    parser = argparse.ArgumentParser(description="Write SHA-256 integrity hashes for an existing run.")
    parser.add_argument("--config", default="configs/final_v2.yaml", help="Config path relative to project root.")
    parser.add_argument("--run-id", default=None, help="Existing run id. Defaults to latest run.")
    args = parser.parse_args()

    cliConfig = loadConfig(args.config)
    runId = args.run_id or getLatestRunId(cliConfig)
    config = loadConfigForExistingRun(args.config, runId=runId)
    runPaths = makeExistingRunPaths(config, runId)
    outputPath = writeIntegrityManifest(runPaths)
    print(f"Integrity manifest written: {outputPath}")


if __name__ == "__main__":
    main()
