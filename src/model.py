import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class EarlyFusionResNet18(nn.Module):
    """
    Modified ResNet-18 for early fusion of 4-channel inputs (RGB + Thermal).
    Designed for low-power edge deployment (e.g., drones).
    Outputs binary logits (Fire vs. No Fire).
    """
    def __init__(self, pretrained=True):
        super(EarlyFusionResNet18, self).__init__()
        
        # Load the base ResNet-18 model
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        
        # 1. Modify the first convolutional layer to accept 4 channels
        original_conv1 = self.backbone.conv1
        
        # Create a new Conv2d layer with in_channels=4
        new_conv1 = nn.Conv2d(
            in_channels=4,
            out_channels=original_conv1.out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=original_conv1.bias is not None
        )
        
        if pretrained:
            with torch.no_grad():
                # Copy the pretrained weights for the RGB channels (channels 0, 1, 2)
                new_conv1.weight[:, :3, :, :] = original_conv1.weight
                
                # Initialize the 4th channel (Thermal) using the mean of the RGB weights
                # This is a standard practice for adding input channels to pretrained networks
                new_conv1.weight[:, 3:4, :, :] = original_conv1.weight.mean(dim=1, keepdim=True)
                
                if original_conv1.bias is not None:
                    new_conv1.bias = original_conv1.bias
                    
        # Replace the conv1 layer
        self.backbone.conv1 = new_conv1
        
        # 2. Modify the classification head for binary classification
        num_ftrs = self.backbone.fc.in_features
        # Output is 1 channel for binary classification with BCEWithLogitsLoss
        self.backbone.fc = nn.Linear(num_ftrs, 1)

    def forward(self, x):
        """
        x: Tensor of shape (Batch, 4, H, W)
        Returns: logits of shape (Batch, 1)
        """
        return self.backbone(x)

def build_model(pretrained=True):
    """
    Factory function to instantiate the early fusion model.
    """
    return EarlyFusionResNet18(pretrained=pretrained)
