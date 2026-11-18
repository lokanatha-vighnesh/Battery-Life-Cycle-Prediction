import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class BatteryDataset(Dataset):
    def __init__(self, data, image=False):
        self.delta = torch.as_tensor(data["delta"], dtype=torch.float32)
        self.summary = torch.as_tensor(data["summary"], dtype=torch.float32)
        self.image = torch.as_tensor(data["image"], dtype=torch.float32)
        self.y_log = torch.as_tensor(np.log(data["y"]), dtype=torch.float32)
        self.use_image = image

    def __len__(self):
        return len(self.y_log)

    def __getitem__(self, index):
        if self.use_image:
            return self.image[index], self.y_log[index]
        return self.delta[index], self.summary[index], self.y_log[index]


class CNN2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(), nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 2 * 4, 32), nn.ReLU(), nn.Dropout(0.30),
            nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1),
        )

    def forward(self, image):
        return self.head(self.features(image)).squeeze(1)


class NoAttentionCNN(nn.Module):
    def __init__(self, n_summary=6):
        super().__init__()
        self.curve = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.encoder = nn.Sequential(
            nn.Linear(n_summary, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, delta, summary):
        curve_features = self.curve(delta.unsqueeze(1))
        temporal_features = self.encoder(summary).mean(dim=1)
        return self.head(torch.cat([curve_features, temporal_features], dim=1)).squeeze(1)


class TemporalAttentionCNN(nn.Module):
    def __init__(self, n_summary=6):
        super().__init__()
        self.curve = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.encoder = nn.Sequential(
            nn.Linear(n_summary, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(),
        )
        self.attention = nn.Linear(64, 1)
        self.head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, delta, summary):
        curve_features = self.curve(delta.unsqueeze(1))
        temporal = self.encoder(summary)
        weights = torch.softmax(self.attention(temporal).squeeze(-1), dim=1)
        context = torch.sum(temporal * weights.unsqueeze(-1), dim=1)
        return self.head(torch.cat([curve_features, context], dim=1)).squeeze(1)


def build_model(name, n_summary=6):
    if name == "no_attention":
        return NoAttentionCNN(n_summary)
    if name == "temporal_attention":
        return TemporalAttentionCNN(n_summary)
    if name == "cnn_2d":
        return CNN2D()
    raise ValueError(f"Unknown model: {name}")
