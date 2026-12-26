"""A small trusted-source example for MNIST or an image folder."""

from torch import nn


class ResidualNet(nn.Module):
    def __init__(self, shape, labels):
        super().__init__()
        channels, height, width = shape
        self.stem = nn.Conv2d(channels, 12, 3, padding=1)
        self.shared = nn.Conv2d(12, 12, 3, padding=1)
        self.activation = nn.ReLU()
        self.pool = nn.MaxPool2d(4)
        self.head = nn.Linear(12 * (height // 4) * (width // 4), labels)

    def forward(self, x):
        h = self.stem(x)
        hidden = self.activation(self.shared(h))
        hidden = self.activation(h + self.shared(hidden))
        return self.head(self.pool(hidden).flatten(1))


def build_model(input_shape, num_classes):
    return ResidualNet(input_shape, num_classes)


TAPS = ["stem", "shared", "activation", "pool", "head"]
