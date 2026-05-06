from __future__ import annotations

import torch

from .config import SSASLMConfig
from .model import SSASLM


def load_ssa_slm_checkpoint(path: str, device: torch.device | str = "cpu") -> SSASLM:
    ckpt = torch.load(path, map_location=device)
    config = SSASLMConfig(**ckpt["config"])
    model = SSASLM(config)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device)
