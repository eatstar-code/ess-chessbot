"""Ultra-lightweight neural evaluation network for zero-base evolutionary chess."""

from __future__ import annotations

import copy
from typing import Any, Dict, Sequence, Union

import chess
import torch
import torch.nn as nn

from engine.encoding import BOARD_SIZE, FLAT_SIZE, NUM_CHANNELS, encode_boards


def get_device(device: Union[str, torch.device] = "auto") -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' into a `torch.device`."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


class ChessEvalNet(nn.Module):
    """Compact CNN+MLP position evaluator outputting scalar scores in [-1, 1].

    Output convention:
        +1.0 -> strongly favors White
        -1.0 -> strongly favors Black
         0.0 -> balanced / unclear

    Designed with minimal parameters (~21K by default) to make evolutionary
    search and batched T4 GPU inference fast and sample-efficient.
    """

    def __init__(
        self,
        in_channels: int = NUM_CHANNELS,
        conv_channels: int = 16,
        head_channels: int = 8,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.conv_channels = conv_channels
        self.head_channels = head_channels
        self.hidden_dim = hidden_dim

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, conv_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(conv_channels, head_channels, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(head_channels * BOARD_SIZE * BOARD_SIZE, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate a batch of encoded board tensors.

        Args:
            x: Tensor of shape `(B, C, 8, 8)`, `(C, 8, 8)`, `(B, C*64)`, or `(C*64,)`.

        Returns:
            1D Tensor of shape `(B,)` with values in `[-1.0, 1.0]`.
        """
        if x.ndim == 1:
            x = x.view(1, self.in_channels, BOARD_SIZE, BOARD_SIZE)
        elif x.ndim == 2:
            if x.shape[1] != self.in_channels * BOARD_SIZE * BOARD_SIZE:
                raise ValueError(
                    f"Expected flattened width {FLAT_SIZE}, got {x.shape[1]}"
                )
            x = x.view(x.shape[0], self.in_channels, BOARD_SIZE, BOARD_SIZE)
        elif x.ndim == 3:
            x = x.unsqueeze(0)
        elif x.ndim != 4:
            raise ValueError(f"Unsupported input rank {x.ndim} for ChessEvalNet")

        h = self.conv(x)
        out = self.head(h)
        return out.squeeze(-1)

    @torch.inference_mode()
    def evaluate_boards(
        self,
        boards: Sequence[chess.Board],
        device: Union[str, torch.device, None] = None,
    ) -> torch.Tensor:
        """Encode and batch-evaluate a sequence of `chess.Board` states."""
        if device is None:
            device = next(self.parameters()).device
        else:
            device = get_device(device)
        batch = encode_boards(boards, device=device)
        if batch.shape[0] == 0:
            return torch.empty((0,), dtype=torch.float32, device=device)
        return self(batch)

    def num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters())

    def get_config(self) -> Dict[str, Any]:
        """Return serializable architecture config."""
        return {
            "in_channels": self.in_channels,
            "conv_channels": self.conv_channels,
            "head_channels": self.head_channels,
            "hidden_dim": self.hidden_dim,
        }

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "ChessEvalNet":
        """Instantiate `ChessEvalNet` from a config dictionary."""
        return cls(
            in_channels=int(cfg.get("in_channels", NUM_CHANNELS)),
            conv_channels=int(cfg.get("conv_channels", 16)),
            head_channels=int(cfg.get("head_channels", 8)),
            hidden_dim=int(cfg.get("hidden_dim", 32)),
        )

    def clone(self) -> "ChessEvalNet":
        """Create an independent deep copy of this network on the same device."""
        device = next(self.parameters()).device
        cloned = ChessEvalNet.from_config(self.get_config()).to(device)
        cloned.load_state_dict(copy.deepcopy(self.state_dict()))
        cloned.eval()
        return cloned
