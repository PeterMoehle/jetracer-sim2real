from torch import nn

class PilotCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Input: 3 x 224 x 224
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),   # -> 24 x 112 x 112
            nn.ELU(inplace=True),
            nn.Conv2d(24, 36, kernel_size=5, stride=2, padding=2),  # -> 36 x 56 x 56
            nn.ELU(inplace=True),
            nn.Conv2d(36, 48, kernel_size=5, stride=2, padding=2),  # -> 48 x 28 x 28
            nn.ELU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),  # -> 64 x 14 x 14
            nn.ELU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # -> 64 x 7 x 7
            nn.ELU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, stride=2, padding=1),  # -> 32 x 4 x 4 (preserves left/right!)
            nn.ELU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Flatten(),             # 32 * 4 * 4 = 512 spatial features
            nn.Dropout(0.3),
            nn.Linear(512, 100),
            nn.ELU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(100, 32),
            nn.ELU(inplace=True),
            nn.Linear(32, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.head(self.features(x))
