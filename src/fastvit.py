import timm 
import torch.nn as nn
import torch
from src.constants import IMG_SIZE

# fastvit model
def get_fastvit_model(num_classes=5, model_name='fastvit_sa12', pretrained=True, freeze_backbone=False):
    """
    load a pretrained FastViT model from timm and replace the classifier head
    """
    print(f"Loading FastViT model: {model_name}...")
    backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
    
    # freeze to free memory
    if freeze_backbone:
        for param in backbone.parameters():
            param.requires_grad = False
    
    # get the number of features from the model by doing forward pass
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        features = backbone(dummy_input)
        print(f"FastViT feature shape: {features.shape}")
        
        if len(features.shape) == 4:
            num_ftrs = features.shape[1]
            class FastViTWrapper(nn.Module):
                def __init__(self, backbone, num_features, num_classes):
                    super().__init__()
                    self.backbone = backbone
                    self.pool = nn.AdaptiveAvgPool2d(1)
                    self.flatten = nn.Flatten()
                    self.head = nn.Linear(num_features, num_classes)
                
                def forward(self, x):
                    x = self.backbone(x)
                    x = self.pool(x)    
                    x = self.flatten(x) 
                    x = self.head(x)    
                    return x
            
            model = FastViTWrapper(backbone, num_ftrs, num_classes)
            
        elif len(features.shape) == 3:
            if features.shape[-1] > features.shape[1]:
                num_ftrs = features.shape[-1]
                class FastViTWrapper(nn.Module):
                    def __init__(self, backbone, num_features, num_classes):
                        super().__init__()
                        self.backbone = backbone
                        self.head = nn.Linear(num_features, num_classes)
                    
                    def forward(self, x):
                        x = self.backbone(x)
                        x = x.mean(dim=1)   
                        x = self.head(x)    
                        return x
            else:
                num_ftrs = features.shape[1]
                class FastViTWrapper(nn.Module):
                    def __init__(self, backbone, num_features, num_classes):
                        super().__init__()
                        self.backbone = backbone
                        self.head = nn.Linear(num_features, num_classes)
                    
                    def forward(self, x):
                        x = self.backbone(x)
                        x = x.mean(dim=2)   
                        x = self.head(x)    
                        return x
            
            model = FastViTWrapper(backbone, num_ftrs, num_classes)
            
        else:
            num_ftrs = features.shape[1]
            class FastViTWrapper(nn.Module):
                def __init__(self, backbone, num_features, num_classes):
                    super().__init__()
                    self.backbone = backbone
                    self.head = nn.Linear(num_features, num_classes)
                
                def forward(self, x):
                    x = self.backbone(x)  
                    x = self.head(x)      
                    return x
            
            model = FastViTWrapper(backbone, num_ftrs, num_classes)
    
    return model

# fastvit_model = get_fastvit_model(num_classes=NUM_CLASSES, model_name='fastvit_sa12', pretrained=True, freeze_backbone=False)
# fastvit_model = fastvit_model.to(device)
# 
# # Define Optimizer and Loss for FastViT
# # Using Cross-Entropy Loss (same as ResNet50)
# criterion_fastvit = nn.CrossEntropyLoss()
# # Adam optimizer with learning rate for fine-tuning
# optimizer_fastvit = optim.Adam(fastvit_model.parameters(), lr=0.0001)