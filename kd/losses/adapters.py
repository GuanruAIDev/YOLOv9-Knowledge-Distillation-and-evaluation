"""1x1 channel adapters (student -> teacher). Only used in the KD branch, not exported."""
from torch import nn


class ChannelAdapter(nn.Module):
    def __init__(self, student_channels: int, teacher_channels: int, bn: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(student_channels, teacher_channels, 1, bias=not bn)
        self.bn = nn.BatchNorm2d(teacher_channels) if bn else nn.Identity()

    def forward(self, x):
        return self.bn(self.conv(x))


def build_adapter(student_channels: int, teacher_channels: int, always: bool = False, bn: bool = True) -> nn.Module:
    if student_channels == teacher_channels and not always:
        return nn.Identity()
    return ChannelAdapter(student_channels, teacher_channels, bn=bn)


def build_adapters(student_channels, teacher_channels, always: bool = False, bn: bool = True) -> nn.ModuleList:
    return nn.ModuleList(
        build_adapter(s, t, always=always, bn=bn) for s, t in zip(student_channels, teacher_channels)
    )
