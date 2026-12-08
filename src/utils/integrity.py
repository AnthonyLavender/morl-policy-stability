from pathlib import Path
import hashlib
import pandas as pd

from src.utils.logging import writeRowsCsv


LOCKED_LOG_NAMES = [
    "train_episode_logs.csv",
    "eval_episode_logs.csv",
    "eval_step_logs.csv",
    "meal_catalogue.csv",
    "catalogue_stats.json",
]

SOURCE_GLOBS = [
    "src/**/*.py",
    "scripts/**/*.py",
    "tests/**/*.py",
    "configs/*.yaml",
    "README.md",
    "FINAL_RUN.md",
    "requirements.txt",
    "pytest.ini",
]


def sha256File(filePath):
    hashObject = hashlib.sha256()
    with Path(filePath).open("rb") as inputFile:
        for chunk in iter(lambda: inputFile.read(1024 * 1024), b""):
            hashObject.update(chunk)
    return hashObject.hexdigest()


def _manifestRows(runPaths):
    rows = []
    projectRoot = Path(runPaths["projectRoot"])
    for fileName in LOCKED_LOG_NAMES:
        filePath = Path(runPaths["logsDir"]) / fileName
        if filePath.exists():
            rows.append(("raw_log", filePath))

    for filePath in sorted(Path(runPaths["checkpointsDir"]).glob("*.pt")):
        rows.append(("checkpoint", filePath))

    for fileName in ["model_manifest.csv"]:
        filePath = Path(runPaths["checkpointsDir"]) / fileName
        if filePath.exists():
            rows.append(("checkpoint_manifest", filePath))

    for fileName in ["resolvedConfig.yaml", "run_manifest.json"]:
        filePath = Path(runPaths["resultsDir"]) / fileName
        if filePath.exists():
            rows.append(("result_manifest", filePath))

    sourcePaths = set()
    for pattern in SOURCE_GLOBS:
        sourcePaths.update(path for path in projectRoot.glob(pattern) if path.is_file())
    rows.extend(("source_file", filePath) for filePath in sorted(sourcePaths))

    return [
        {
            "runId": runPaths["runId"],
            "artifactRole": artifactRole,
            "relativePath": filePath.relative_to(projectRoot).as_posix(),
            "sizeBytes": int(filePath.stat().st_size),
            "sha256": sha256File(filePath),
        }
        for artifactRole, filePath in rows
    ]


def writeIntegrityManifest(runPaths):
    outputPath = Path(runPaths["resultsDir"]) / "integrity_manifest.csv"
    rows = _manifestRows(runPaths)
    writeRowsCsv(outputPath, rows)
    return outputPath


def validateIntegrityManifest(runPaths):
    manifestPath = Path(runPaths["resultsDir"]) / "integrity_manifest.csv"
    if not manifestPath.exists() or manifestPath.stat().st_size == 0:
        return [str(manifestPath)]

    projectRoot = Path(runPaths["projectRoot"])
    manifestFrame = pd.read_csv(manifestPath)
    failures = []
    for _, row in manifestFrame.iterrows():
        filePath = projectRoot / str(row["relativePath"])
        if not filePath.exists():
            failures.append(f"{filePath}:missing")
            continue
        sizeBytes = int(filePath.stat().st_size)
        if sizeBytes != int(row["sizeBytes"]):
            failures.append(f"{filePath}:size")
            continue
        if sha256File(filePath) != str(row["sha256"]):
            failures.append(f"{filePath}:sha256")
    return failures
