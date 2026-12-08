from pathlib import Path
import sys

projectRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(projectRoot))

from scripts.runAllMvp import main as runAllMain


if __name__ == "__main__":
    # Reuse the full pipeline with the tiny smoke config so the same path is tested.
    sys.argv = [sys.argv[0], "--config", "configs/smoke.yaml"]
    runAllMain()
