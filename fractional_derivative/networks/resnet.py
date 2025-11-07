# https://github.com/nouhautayomi/resnet-cifar-pytorch
import torch
import torch.nn as nn


def conv3x3(in_planes, out_planes, stride):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, activation_fc, in_planes, planes, stride):
        super(BasicBlock, self).__init__()
        self._act_fn_pool = nn.ModuleList(
            [
                activation_fc(),
                activation_fc(),
            ]
        )
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.conv2 = conv3x3(planes, planes, 1)
        self.bn1 = nn.BatchNorm2d(planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = self._act_fn_pool[0](self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self._act_fn_pool[1](out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, activation_fc, in_planes, planes, stride):
        super(Bottleneck, self).__init__()
        self._act_fn_pool = nn.ModuleList([activation_fc() for _ in range(3)])
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = self._act_fn_pool[0](self.bn1(self.conv1(x)))
        out = self._act_fn_pool[1](self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = self._act_fn_pool[2](out)
        return out


class ResNetImageNet(nn.Module):
    def __init__(self, activation_fc, block, num_blocks, num_classes):
        super(ResNetImageNet, self).__init__()
        self.act_fn_pool = nn.ModuleList()
        self.in_planes = 64
        self.act_fn_pool.append(activation_fc())

        # for imagenet -> bigger input res
        self.conv1 = nn.Conv2d(3, self.in_planes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_planes)
        self.layer1 = self._make_layer(activation_fc, block, 64, num_blocks[0], 1)
        self.layer2 = self._make_layer(activation_fc, block, 128, num_blocks[1], 2)
        self.layer3 = self._make_layer(activation_fc, block, 256, num_blocks[2], 2)
        self.layer4 = self._make_layer(activation_fc, block, 512, num_blocks[3], 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, activation_fc, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(activation_fc, self.in_planes, planes, stride))
            self.act_fn_pool.extend(layers[-1]._act_fn_pool)
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.act_fn_pool[0](self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avg_pool(out)
        out = torch.flatten(out, 1)
        out = self.linear(out)
        return out


class ResNetCIFAR10(nn.Module):
    def __init__(self, activation_fc, block, num_blocks, num_classes):
        super(ResNetCIFAR10, self).__init__()
        self.act_fn_pool = nn.ModuleList()
        self.in_planes = 16
        self.act_fn_pool.append(activation_fc())

        self.conv1 = conv3x3(3, self.in_planes, 1)
        self.bn1 = nn.BatchNorm2d(self.in_planes)
        self.layer1 = self._make_layer(activation_fc, block, 16, num_blocks[0], 1)
        self.layer2 = self._make_layer(activation_fc, block, 32, num_blocks[1], 2)
        self.layer3 = self._make_layer(activation_fc, block, 64, num_blocks[2], 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(64 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, activation_fc, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(activation_fc, self.in_planes, planes, stride))
            self.act_fn_pool.extend(layers[-1]._act_fn_pool)
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.act_fn_pool[0](self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avg_pool(out)
        out = torch.flatten(out, 1)
        out = self.linear(out)
        return out


def resnet18(activation_fc, num_classes=10):
    return ResNetImageNet(activation_fc, BasicBlock, [2, 2, 2, 2], num_classes)


def resnet18a(activation_fc, num_classes=10):
    return ResNetCIFAR10(activation_fc, BasicBlock, [2, 2, 2], num_classes)


def resnet20(activation_fc, num_classes=10):
    return ResNetCIFAR10(activation_fc, BasicBlock, [3, 3, 3], num_classes)


def resnet32(activation_fc, num_classes=10):
    return ResNetCIFAR10(activation_fc, BasicBlock, [5, 5, 5], num_classes)


def resnet34(activation_fc, num_classes=10):
    return ResNetImageNet(activation_fc, BasicBlock, [3, 4, 6, 3], num_classes)


def resnet44(activation_fc, num_classes=10):
    return ResNetCIFAR10(activation_fc, BasicBlock, [7, 7, 7], num_classes)


def resnet50(activation_fc, num_classes=10):
    return ResNetImageNet(activation_fc, Bottleneck, [3, 4, 6, 3], num_classes)


def resnet56(activation_fc, num_classes=10):
    return ResNetCIFAR10(activation_fc, BasicBlock, [9, 9, 9], num_classes)


def resnet101(activation_fc, num_classes=10):
    return ResNetImageNet(activation_fc, Bottleneck, [3, 4, 23, 3], num_classes)


def resnet110(activation_fc, num_classes=10):
    return ResNetCIFAR10(activation_fc, BasicBlock, [18, 18, 18], num_classes)


def resnet152(activation_fc, num_classes=10):
    return ResNetImageNet(activation_fc, Bottleneck, [3, 8, 36, 3], num_classes)


def resnet1202(activation_fc, num_classes=10):
    return ResNetCIFAR10(activation_fc, BasicBlock, [200, 200, 200], num_classes)
