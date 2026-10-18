import torch  # Core PyTorch library for tensors and deep learning
import torch.nn as nn  # Neural network layers and building blocks
from torchvision.models import resnet18, ResNet18_Weights  # Pretrained ResNet-18 model and weights

class EarlyFusionResNet18(nn.Module):
    """
    Modified ResNet-18 for early fusion of 4-channel inputs (RGB + Thermal).
    Designed for low-power edge deployment (e.g., drones).
    Outputs binary logits (Fire vs. No Fire).
    """
    def __init__(self, pretrained=True):
        super(EarlyFusionResNet18, self).__init__()  # Initialize base PyTorch Module
        
        # Load the base ResNet-18 model (with ImageNet weights if pretrained=True)
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        
        # 1. Modify the first convolutional layer to accept 4 channels
        original_conv1 = self.backbone.conv1  # Save original 3-channel first layer
        
        # Create a new Conv2d layer with in_channels=4 (Red, Green, Blue, Thermal)
        new_conv1 = nn.Conv2d(
            in_channels=4,  # 3 RGB channels + 1 Thermal channel
            out_channels=original_conv1.out_channels,  # Keep same number of output filters (64)
            kernel_size=original_conv1.kernel_size,  # Keep same 7x7 filter size
            stride=original_conv1.stride,  # Keep same stride (2)
            padding=original_conv1.padding,  # Keep same padding (3)
            bias=original_conv1.bias is not None  # Keep bias setting from original layer
        )
        
        # Copy pretrained weights into our new 4-channel layer
        if pretrained:
            with torch.no_grad():  # Disable gradient tracking while copying weights
                # Copy the pretrained weights for the RGB channels (channels 0, 1, 2)
                new_conv1.weight[:, :3, :, :] = original_conv1.weight
                
                # Initialize the 4th channel (Thermal) using the mean of the RGB weights
                # This is a standard practice for adding input channels to pretrained networks
                new_conv1.weight[:, 3:4, :, :] = original_conv1.weight.mean(dim=1, keepdim=True)
                
                # Copy bias values if the original layer had a bias
                if original_conv1.bias is not None:
                    new_conv1.bias = original_conv1.bias
                    
        # Replace the old 3-channel conv1 layer with our new 4-channel conv1 layer
        self.backbone.conv1 = new_conv1
        
        # 2. Modify the classification head for binary classification
        num_ftrs = self.backbone.fc.in_features  # Get input feature count of the final layer (512)
        # Output is 1 channel for binary classification with BCEWithLogitsLoss (Fire vs. No Fire)
        self.backbone.fc = nn.Linear(num_ftrs, 1)

    def forward(self, x):
        """
        x: Tensor of shape (Batch, 4, H, W)
        Returns: logits of shape (Batch, 1)
        """
        return self.backbone(x)  # Run the 4-channel input through ResNet-18

def build_model(pretrained=True):
    """
    Factory function to instantiate the early fusion model.
    """
    return EarlyFusionResNet18(pretrained=pretrained)  # Create and return the model
