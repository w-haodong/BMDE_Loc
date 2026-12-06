"""Multiscale image features and fixed positional encodings."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def position_encoding(dimension, height, width):
    frequency = torch.exp(torch.arange(dimension // 4).float() * (-math.log(10000.) / (dimension // 4)))
    y = torch.linspace(0., 1., height)[:, None] * 2 * math.pi * frequency[None]
    x = torch.linspace(0., 1., width)[:, None] * 2 * math.pi * frequency[None]
    y = torch.cat((y.sin(), y.cos()), -1).T[:, :, None].expand(-1, -1, width)
    x = torch.cat((x.sin(), x.cos()), -1).T[:, None, :].expand(-1, height, -1)
    return torch.cat((x, y), 0)[None]


class MultiResolutionContext(nn.Module):
    def __init__(self, channels, dimension, query_dim):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, dimension, 1, bias=False),
                          nn.GroupNorm(8, dimension), nn.GELU()) for c in channels])
        self.semantic = nn.Conv2d(4 * dimension, query_dim, 1)
        self.spatial = nn.Sequential(nn.Conv2d(4 * dimension, dimension, 1), nn.GELU())
        self.joint_context = nn.Conv2d(query_dim, dimension, 1)

    def prepare(self, features):
        return [branch(feature) for branch, feature in zip(self.branches, features)]

    def semantic_field(self, native):
        return self.semantic(torch.cat([F.adaptive_avg_pool2d(x, native[-1].shape[-2:]) for x in native], 1))

    def spatial_field(self, native):
        size = native[0].shape[-2:]
        return self.spatial(torch.cat([F.interpolate(x, size=size, mode='bilinear', align_corners=True)
                                       for x in native], 1))

    def add_image_context(self, field, image_context):
        return field + F.interpolate(self.joint_context(image_context), size=field.shape[-2:],
                                     mode='bilinear', align_corners=True)

    def fine_field(self, native, image_context):
        return self.add_image_context(self.spatial_field(native), image_context)
