import random
import numpy as np


def setGlobalSeeds(seed):
    """Set every seed used by this small project for reproducible CPU runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        # Tests for pure environment logic can still run without torch installed.
        pass
