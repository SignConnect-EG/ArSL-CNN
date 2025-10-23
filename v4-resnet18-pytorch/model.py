import torch
import torch.nn as nn
import torchvision.models as models 

class ResNet18Model(nn.Module):
    """
    Modified ResNet-18 model using Transfer Learning for ArSL classification.
    Image size input is 416x416.
    """
    def __init__(self, num_classes=32):
        super(ResNet18Model, self).__init__()
        
        # Load the pre-trained ResNet18 model
        self.base_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # 1. Freeze all layers initially (default Transfer Learning strategy)
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        # 2. Unfreeze Layer 3, Layer 4, and the final FC layer for fine-tuning
        # This is CRITICAL for achieving higher accuracy (e.g., +90%)
        for param in self.base_model.layer3.parameters():
            param.requires_grad = True
            
        for param in self.base_model.layer4.parameters():
            param.requires_grad = True
            
        # 3. Replace the final classification layer
        num_ftrs = self.base_model.fc.in_features
        self.base_model.fc = nn.Linear(num_ftrs, num_classes)
        # Note: The new FC layer is automatically unfrozen (requires_grad=True)

    def forward(self, x):
        return self.base_model(x)

# Example Usage (optional)
if __name__ == '__main__':
    # Test a dummy input with the new 416x416 size
    dummy_input = torch.randn(1, 3, 416, 416)
    model = ResNet18Model(num_classes=32)
    output = model(dummy_input)
    
    print(f"ResNet18 Output shape (Batch Size, Num Classes): {output.shape}")