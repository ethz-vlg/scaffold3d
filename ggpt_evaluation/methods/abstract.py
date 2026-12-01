from __future__ import annotations

from typing import Dict

import torch


class ModelRunner:
    name: str

    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def close(self) -> None:
        return
