from datetime import datetime
from pathlib import Path
import csv
import json
import platform
import subprocess
import sys
import time
import pandas as pd
import numpy as np

from src.utils.config import saveConfig

try:
    import torch
except ImportError:  # pragma: no cover - only relevant if torch is not installed.
    torch = None


def getProjectRoot():
    return Path(__file__).resolve().parents[2]


def makeRunId(runName):
    timestampText = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{runName}-{timestampText}"


def makeRunPaths(config, runId=None):
    """Create the standard dissertation output folders for one experiment run."""
    projectRoot = getProjectRoot()
    outputRoot = projectRoot / config.get("outputRoot", "outputs")
    runId = runId or makeRunId(config.get("runName", "run"))

    runPaths = {
        "projectRoot": projectRoot,
        "outputRoot": outputRoot,
        "runId": runId,
        "logsDir": outputRoot / "logs" / runId,
        "resultsDir": outputRoot / "results" / runId,
        "plotsDir": outputRoot / "plots" / runId,
        "checkpointsDir": outputRoot / "checkpoints" / runId,
        "tablesDir": outputRoot / "tables" / runId,
    }
    for thisKey, thisPath in runPaths.items():
        if thisKey.endswith("Dir") or thisKey == "outputRoot":
            thisPath.mkdir(parents=True, exist_ok=True)

    saveConfig(config, runPaths["resultsDir"] / "resolvedConfig.yaml")
    (outputRoot / "latestRunId.txt").write_text(runId, encoding="utf-8")
    return runPaths


def getGitCommit(projectRoot):
    """Return the current git commit when available, otherwise a stable marker."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=projectRoot,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip() or "unavailable"
    except Exception:
        return "unavailable"


def writeRunManifest(config, runPaths, configPath, scenarioCount=0, modelCount=0):
    """Save reproducibility metadata needed to audit a dissertation run."""
    manifest = {
        "runId": runPaths["runId"],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "configPath": str(configPath),
        "gitCommit": getGitCommit(runPaths["projectRoot"]),
        "pythonVersion": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "torchVersion": torch.__version__ if torch is not None else "unavailable",
        "numpyVersion": np.__version__,
        "pandasVersion": pd.__version__,
        "device": config.get("device", "cpu"),
        "seeds": list(config.get("seeds", [])),
        "trainingEpisodes": int(config.get("training", {}).get("episodes", 0)),
        "evaluationEpisodes": int(config.get("evaluation", {}).get("episodes", 0)),
        "scenarioCount": int(scenarioCount),
        "modelCount": int(modelCount),
    }
    writeJson(runPaths["resultsDir"] / "run_manifest.json", manifest)
    return manifest


def getLatestRunId(config):
    latestPath = getProjectRoot() / config.get("outputRoot", "outputs") / "latestRunId.txt"
    if not latestPath.exists():
        raise FileNotFoundError("No latestRunId.txt found. Run training first or pass --run-id.")
    return latestPath.read_text(encoding="utf-8").strip()


def makeExistingRunPaths(config, runId):
    """Return paths for an existing run without creating a new run id."""
    projectRoot = getProjectRoot()
    outputRoot = projectRoot / config.get("outputRoot", "outputs")
    runPaths = {
        "projectRoot": projectRoot,
        "outputRoot": outputRoot,
        "runId": runId,
        "logsDir": outputRoot / "logs" / runId,
        "resultsDir": outputRoot / "results" / runId,
        "plotsDir": outputRoot / "plots" / runId,
        "checkpointsDir": outputRoot / "checkpoints" / runId,
        "tablesDir": outputRoot / "tables" / runId,
    }
    for thisKey, thisPath in runPaths.items():
        if thisKey.endswith("Dir") or thisKey == "outputRoot":
            thisPath.mkdir(parents=True, exist_ok=True)
    return runPaths


def writeRowsCsv(outputPath, rows):
    """Write a list of dictionaries to CSV, keeping field order from the first row."""
    outputPath = Path(outputPath)
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        outputPath.write_text("", encoding="utf-8")
        return

    fieldNames = list(rows[0].keys())
    with _openWithRetry(outputPath, "w", newline="", encoding="utf-8") as outputFile:
        writer = csv.DictWriter(outputFile, fieldnames=fieldNames)
        writer.writeheader()
        writer.writerows(rows)


def appendRowsCsv(outputPath, rows):
    """Append dictionaries to CSV; useful for long training loops."""
    outputPath = Path(outputPath)
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return

    fileExists = outputPath.exists() and outputPath.stat().st_size > 0
    fieldNames = list(rows[0].keys())
    with _openWithRetry(outputPath, "a", newline="", encoding="utf-8") as outputFile:
        writer = csv.DictWriter(outputFile, fieldnames=fieldNames)
        if not fileExists:
            writer.writeheader()
        writer.writerows(rows)


def writeJson(outputPath, payload):
    outputPath = Path(outputPath)
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    with _openWithRetry(outputPath, "w", encoding="utf-8") as outputFile:
        json.dump(payload, outputFile, indent=2)


def readCsvIfExists(inputPath):
    inputPath = Path(inputPath)
    if not inputPath.exists() or inputPath.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(inputPath)


def _openWithRetry(outputPath, mode, retries=8, delaySeconds=0.25, **kwargs):
    """Open output files robustly when cloud sync briefly locks them on Windows."""
    lastError = None
    for attemptIndex in range(retries):
        try:
            return Path(outputPath).open(mode, **kwargs)
        except PermissionError as error:
            lastError = error
            time.sleep(delaySeconds * (attemptIndex + 1))
    raise lastError
