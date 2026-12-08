from pathlib import Path
from copy import deepcopy
import yaml


def deepMerge(baseConfig, overrideConfig):
    """Recursively apply an override while leaving unspecified defaults unchanged."""
    mergedConfig = deepcopy(baseConfig)
    for thisKey, thisValue in overrideConfig.items():
        if (
            isinstance(thisValue, dict)
            and thisKey in mergedConfig
            and isinstance(mergedConfig[thisKey], dict)
        ):
            mergedConfig[thisKey] = deepMerge(mergedConfig[thisKey], thisValue)
        else:
            mergedConfig[thisKey] = deepcopy(thisValue)
    return mergedConfig


def loadYaml(configPath):
    with Path(configPath).open("r", encoding="utf-8") as configFile:
        return yaml.safe_load(configFile)


def loadConfig(configPath=None):
    """Load the shared defaults and apply an optional YAML override."""
    projectRoot = Path(__file__).resolve().parents[2]
    defaultPath = projectRoot / "configs" / "default.yaml"
    baseConfig = loadYaml(defaultPath)
    if configPath is None:
        return baseConfig

    overridePath = Path(configPath)
    if not overridePath.is_absolute():
        overridePath = projectRoot / overridePath
    overrideConfig = loadYaml(overridePath)
    return deepMerge(baseConfig, overrideConfig)


def loadStoredRunConfig(runId, outputRoot="outputs"):
    """Load the resolved config stored with an existing run."""
    projectRoot = Path(__file__).resolve().parents[2]
    storedPath = projectRoot / outputRoot / "results" / runId / "resolvedConfig.yaml"
    if not storedPath.exists():
        raise FileNotFoundError(f"No stored resolved config found for runId={runId}: {storedPath}")
    return loadYaml(storedPath)


def loadConfigForExistingRun(configPath=None, runId=None):
    """Load a CLI config, but prefer the run's stored resolved config when available."""
    config = loadConfig(configPath)
    if runId is None:
        return config

    projectRoot = Path(__file__).resolve().parents[2]
    storedPath = projectRoot / config.get("outputRoot", "outputs") / "results" / runId / "resolvedConfig.yaml"
    if storedPath.exists():
        return loadYaml(storedPath)
    return config


def saveConfig(config, outputPath):
    outputPath = Path(outputPath)
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    with outputPath.open("w", encoding="utf-8") as outputFile:
        yaml.safe_dump(config, outputFile, sort_keys=False)


def getEpisodeStepCount(configOrEnvConfig):
    """Return episode length from config instead of hard-coding 21 steps."""
    envConfig = configOrEnvConfig.get("environment", configOrEnvConfig)
    episodeDays = int(envConfig.get("episodeDays", 7))
    mealsPerDay = int(envConfig.get("mealsPerDay", 3))
    return episodeDays * mealsPerDay
