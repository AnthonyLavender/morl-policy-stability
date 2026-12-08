from pathlib import Path
import argparse
import sys

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot))

from src.utils.artifacts import validateRunArtifacts
from src.utils.config import loadConfig, loadConfigForExistingRun
from src.utils.logging import getLatestRunId, makeExistingRunPaths


def main():
    parser = argparse.ArgumentParser(description="Check expected raw and report artifacts for a run.")
    parser.add_argument("--config", default="configs/final_v2.yaml", help="Config path relative to project root.")
    parser.add_argument("--run-id", default=None, help="Existing run id. Defaults to latest run.")
    args = parser.parse_args()

    cliConfig = loadConfig(args.config)
    runId = args.run_id or getLatestRunId(cliConfig)
    config = loadConfigForExistingRun(args.config, runId=runId)
    runPaths = makeExistingRunPaths(config, runId)
    missingArtifacts = validateRunArtifacts(runPaths, config=config, resolvedConfig=cliConfig)

    if missingArtifacts:
        print("Missing artifacts:")
        for artifactPath in missingArtifacts:
            print(f"- {artifactPath}")
        raise SystemExit(1)

    print(f"Artifact check passed for runId={runId}")


if __name__ == "__main__":
    main()
