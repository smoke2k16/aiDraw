import torch
from torch import nn


class DigitNet(nn.Module):
    # Сверточная сеть (GroupNorm устойчив к разной ширине картинок) + BiGRU
    def __init__(self, hidden_size=112):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.GroupNorm(8, 24),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(24, 48, 3, padding=1),
            nn.GroupNorm(8, 48),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d((2, 1)),

            nn.Conv2d(48, 80, 3, padding=1),
            nn.GroupNorm(8, 80),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.gru = nn.GRU(80, hidden_size, num_layers=2, bidirectional=True, batch_first=True, dropout=0.15)
        self.fc = nn.Linear(hidden_size * 2, 11)  # 0-9 + blank

    def forward(self, x):
        x = self.cnn(x)
        x = x.mean(dim=2).transpose(1, 2)
        x, _ = self.gru(x)
        return self.fc(x)
