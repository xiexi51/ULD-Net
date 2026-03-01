#Copyright (C) 2023. Huawei Technologies Co., Ltd. All rights reserved.

#This program is free software; you can redistribute it and/or modify it under the terms of the MIT License.

#This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the MIT License for more details.

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath
from timm.models import register_model
import os


# Series informed activation function. Implemented by conv.
class activation(nn.Module):
    def __init__(self, dim, act_num=3):
        super().__init__()
        self.act_num = act_num

        self.bn = nn.BatchNorm2d(dim, eps=1e-6)

        self.conv = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=(act_num * 2 + 1, act_num * 2 + 1), padding=act_num, groups=dim, bias=False)

        nn.init.trunc_normal_(self.conv.weight, std=0.02)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(x)
        x = self.conv(x)
        x = self.bn(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, dim_out, act_num=3, stride=2, ada_pool=None):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim, eps=1e-6),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(dim, dim_out, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim_out, eps=1e-6)
        )
        
        if not ada_pool:
            self.pool = nn.Identity() if stride == 1 else nn.MaxPool2d(stride)
        else:
            self.pool = nn.Identity() if stride == 1 else nn.AdaptiveMaxPool2d((ada_pool, ada_pool))

        self.act = activation(dim_out, act_num)

        self.relu = nn.ReLU()

 
    def forward(self, x):
        out = self.conv1[0](x)
        out = self.conv1[1](out)
        
        out = self.relu(out)
        
        out = self.conv2[0](out)
        out = self.conv2[1](out)

        out = self.pool(out)
        
        out = self.act(out)

        return out

class VanillaNetFull(nn.Module):
    def __init__(self, num_classes, drop_rate, in_chans=3, dims=[96, 192, 384, 768], 
                  act_num=3, strides=[2,2,2,1], ada_pool=None):
        super().__init__()
        # self.drop_rate = drop_rate

        stride, padding = (4, 0) if not ada_pool else (3, 1)
        
        self.stem1 = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=stride, padding=padding),
            nn.BatchNorm2d(dims[0], eps=1e-6),
        )
        self.stem2 = nn.Sequential(
            nn.Conv2d(dims[0], dims[0], kernel_size=1, stride=1),
            nn.BatchNorm2d(dims[0], eps=1e-6),
            activation(dims[0], act_num)
        )

        self.stages = nn.ModuleList()
        for i in range(len(strides)):
            if not ada_pool:
                stage = Block(dim=dims[i], dim_out=dims[i+1], act_num=act_num, stride=strides[i])
            else:
                stage = Block(dim=dims[i], dim_out=dims[i+1], act_num=act_num, stride=strides[i], ada_pool=ada_pool[i])
            self.stages.append(stage)
        self.depth = len(strides)

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.dropout = nn.Dropout(drop_rate)

        self.linear = nn.Linear(dims[-1], num_classes)

        self.stem_relu = nn.ReLU()
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem1[0](x)
        x = self.stem1[1](x)

        x = self.stem_relu(x)

        x = self.stem2[0](x)
        x = self.stem2[1](x)
        x = self.stem2[2](x)

        for i in range(self.depth):
            x = self.stages[i](x)

        x = self.avgpool(x)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = self.linear(x)

        return x



@register_model
def vanillanet_5_full(num_classes, drop_rate):
    model = VanillaNetFull(num_classes, drop_rate, dims=[128*4, 256*4, 512*4, 1024*4], strides=[2,2,2])
    return model

@register_model
def vanillanet_6_full(num_classes, drop_rate):
    model = VanillaNetFull(num_classes, drop_rate, dims=[128*4, 256*4, 512*4, 1024*4, 1024*4], strides=[2,2,2,1])
    return model

@register_model
def vanillanet_7_full(num_classes, drop_rate):
    model = VanillaNetFull(num_classes, drop_rate, dims=[128*4, 128*4, 256*4, 512*4, 1024*4, 1024*4], strides=[1,2,2,2,1])
    return model


