# fl_sim/model.py
import torch
import torch.nn as nn
from torchvision import models

def create_model(num_classes: int = 10) -> nn.Module:
    """
    ResNet18 adapted for CIFAR-10:
      - conv1 -> 3x3, stride 1, padding 1
      - remove maxpool
      - fc -> num_classes
      - initialized from scratch (weights=None)
    """
    m = models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m
