import torch
import torch.nn as nn

from torchvision.models import (
    resnet50,
    ResNet50_Weights
)

def get_transform():
    # this will retrieve all the ResNet50 transforms including:
    # (256) smaller size resize
    # (224, 224) Center Crop
    # ToTensor
    # Normalize with mean and std of ImageNet
    weights = ResNet50_Weights.IMAGENET1K_V1
    return weights.transforms()

def get_encoder(device):

    weights = ResNet50_Weights.IMAGENET1K_V1
    resnet = resnet50(weights=weights)

    encoder = nn.Sequential(
        *list(resnet.children())[:-2]
    )
    encoder = encoder.to(device)

    for param in encoder.parameters():
        param.requires_grad = False

    encoder.eval()

    return encoder