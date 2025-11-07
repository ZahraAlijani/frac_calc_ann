import torch
from torch import nn


class SimpleConvNet(nn.Module):
    """Simple ConvNet taken from https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html"""

    def __init__(self, activation_fc, num_classes=10, **kwargs):
        super().__init__()
        self.act_fn_pool = []

        self.max_pool = nn.MaxPool2d(2, 2)

        self.conv1 = nn.Conv2d(3, 32, 3)
        self.act_fc1 = activation_fc()
        self.act_fn_pool.append(self.act_fc1)

        self.conv2 = nn.Conv2d(32, 64, 3)
        self.act_fc2 = activation_fc()
        self.act_fn_pool.append(self.act_fc2)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.max_pool(self.act_fc1(self.conv1(x)))
        x = self.max_pool(self.act_fc2(self.conv2(x)))
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
