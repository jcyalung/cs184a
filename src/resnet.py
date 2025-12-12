from torchvision import models
import torch.nn as nn
# resnet50 model
def get_resnet_model(num_classes=5, freeze_backbone=False):
    """
    Loads a pretrained ResNet50 and replaces the classifier head.
    """
    print("Loading ResNet50...")


    # pre-trained resnet50
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    
    # freeze layers to free memory
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
            
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model

