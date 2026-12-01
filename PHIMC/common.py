import os
import random

import numpy as np
import torch


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int = 42):
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize(data: np.ndarray) -> np.ndarray:
    min_vals = data.min(axis=1, keepdims=True)
    max_vals = data.max(axis=1, keepdims=True)
    denom = max_vals - min_vals
    denom[denom == 0] = 1.0
    return (data - min_vals) / denom
