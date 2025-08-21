import torch.nn as nn
from torchvision import models

def get_resnet18(num_classes):
    model = models.resnet18(pretrained=True)
    # Replace final fully connected layer
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    return model

def get_resnet18_frozen(num_classes):
    model = models.resnet18(pretrained=True)

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Replace the final layer
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    # Now the final layer's parameters require gradients (trainable)
    for param in model.fc.parameters():
        param.requires_grad = True

    return model