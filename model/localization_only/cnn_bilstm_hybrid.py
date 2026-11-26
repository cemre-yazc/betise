"""Single-scale CNN + BiLSTM for full-series BeTiSe localization.

Input:  (batch, timesteps, 1) normalized observations
Output: (batch, timesteps, 6), ordered as in data_loader.LOC_LABELS

Columns 0:3 are binary anomaly logits (point, collective, contextual).
Columns 3:6 are unconstrained *regime-count scores* for mean, variance,
and trend shifts.  During training, each score is converted into K+1
ordered binary logits and supervised with ordinary pointwise BCE.

No windowing, cropping, pooling or stitching. Each forward pass sees a
complete series. In particular, the head has no fixed maximum shift count.
"""

import torch
from torch import nn


class BeTiSeLocalizationModel(nn.Module):
    """One temporal convolution, one bidirectional LSTM, one 6-output head."""

    def __init__(
        self,
        cnn_channels: int = 64,
        kernel_size: int = 7,
        hidden_size: int = 64,
        dropout: float = 0.1,
        num_labels: int = 6,
    ):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be positive and odd")
        if cnn_channels < 1 or hidden_size < 1 or num_labels != 6:
            raise ValueError("cnn_channels and hidden_size must be positive; num_labels must be 6")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")

        self.cnn = nn.Sequential(
            nn.Conv1d(1, cnn_channels, kernel_size, padding=kernel_size // 2),
            nn.GELU(),
        )
        self.cnn_norm = nn.LayerNorm(cnn_channels)
        self.bilstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=hidden_size,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        fusion_dim = cnn_channels + 2 * hidden_size
        self.localization_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != 1:
            raise ValueError(f"Expected (batch, time, 1), got {tuple(x.shape)}")
        local = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        local = self.cnn_norm(local)
        recurrent, _ = self.bilstm(local)
        fused = torch.cat((local, recurrent), dim=-1)
        return self.localization_head(fused)


CNNBiLSTMHybrid = BeTiSeLocalizationModel
