"""Cycle tokens for the time axis and a convolutional encoder for ordered FFT bins."""
import torch
from torch import nn
from src.models.cycleformer import CycleFormerConfig, CycleTokenBranch
from src.features.dar_transfer_views import GRID_BPM


class CycleDistribution(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = CycleFormerConfig(d_model=16, nhead=2, num_layers=1, dim_feedforward=32,
                                sampling_rate_hz=10, dropout=0.1,
                                heart_periods=(4, 6, 8, 10, 13),
                                respiration_periods=(20, 30, 50, 80))
        self.time = CycleTokenBranch(7, cfg)
        self.frequency = nn.Sequential(nn.Conv1d(7, 16, 5, padding=2), nn.GELU(),
                                       nn.AdaptiveAvgPool1d(8), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(144, 32), nn.GELU(), nn.Linear(32, len(GRID_BPM)))
        self.register_buffer("grid", torch.tensor(GRID_BPM, dtype=torch.float32))

    def distribution(self, time, frequency):
        features = torch.cat((self.time(time), self.frequency(frequency)), dim=1)
        return self.head(features).softmax(dim=-1)

    def forward(self, time, frequency):
        return self.distribution(time, frequency) @ self.grid

    def polarity_loss(self, time, frequency):
        positive = self.distribution(time, frequency)
        negative = self.distribution(-time, frequency)
        return (positive - negative).cumsum(dim=-1).abs().mean()
