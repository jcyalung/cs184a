import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from src.constants import IMG_SIZE

def get_target_layers(model, model_name):
    """Get target layers for Grad-CAM based on model architecture."""
    # resnet50
    if isinstance(model, models.ResNet):
        return [model.layer4[-1].conv3]
    # fastvit
    elif hasattr(model, 'backbone'):
        if hasattr(model.backbone, 'stages'):
            last_stage = model.backbone.stages[-1]
            if hasattr(last_stage, 'blocks') and len(last_stage.blocks) > 0:
                last_block = last_stage.blocks[-1]
                for name, module in last_block.named_modules():
                    if isinstance(module, nn.Conv2d):
                        return [module]
        return None
    else:
        return None

def visualize_gradcam(model, dataloader, device, idx_to_class, num_samples=3, model_name="Model"):
    """
    Visualize Grad-CAM results for sample images from each class.
    """
    model.eval()
    
    target_layers = get_target_layers(model, model_name)
    
    if target_layers is None:
        print(f"\nWarning: Could not determine target layer for {model_name}.")
        print("Skipping Grad-CAM visualization.")
        print("Note: Some transformer architectures may not be compatible with standard Grad-CAM.\n")
        return
    
    try:
        cam = GradCAM(model=model, target_layers=target_layers)
    except Exception as e:
        print(f"\nWarning: Failed to create GradCAM object for {model_name}: {str(e)}")
        print("Skipping Grad-CAM visualization.\n")
        return
    
    samples_by_class = {i: [] for i in range(len(idx_to_class))}
    
    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        for i in range(inputs.size(0)):
            label = labels[i].item()
            if len(samples_by_class[label]) < num_samples:
                samples_by_class[label].append((inputs[i:i+1], label))
        
        if all(len(samples_by_class[i]) >= num_samples for i in range(len(idx_to_class))):
            break
    
    fig, axes = plt.subplots(len(idx_to_class), num_samples + 1, 
                            figsize=(4 * (num_samples + 1), 4 * len(idx_to_class)))
    
    if len(idx_to_class) == 1:
        axes = axes.reshape(1, -1)
    
    for class_idx, class_name in idx_to_class.items():
        samples = samples_by_class[class_idx][:num_samples]
        
        for sample_idx, (input_tensor, true_label) in enumerate(samples):
            with torch.no_grad():
                output = model(input_tensor)
                pred_prob, pred_label = torch.max(torch.softmax(output, dim=1), 1)
                pred_label = pred_label.item()
                pred_prob = pred_prob.item()
            
            try:
                targets = [ClassifierOutputTarget(pred_label)]
                grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
            except Exception as e:
                print(f"Warning: Grad-CAM failed for sample. Error: {str(e)}")
                grayscale_cam = np.zeros((IMG_SIZE, IMG_SIZE))
            
            img = input_tensor[0].cpu()
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img = img * std + mean
            img = img.clamp(0, 1)
            img_np = img.permute(1, 2, 0).numpy()
            
            cam_image = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
            
            if sample_idx == 0:
                ax = axes[class_idx, 0]
                ax.imshow(img_np)
                ax.set_title(f'{class_name}\n(True Label)', fontsize=10, fontweight='bold')
                ax.axis('off')
            
            # Plot Grad-CAM
            ax_cam = axes[class_idx, sample_idx + 1]
            ax_cam.imshow(cam_image)
            color = 'green' if pred_label == true_label else 'red'
            ax_cam.set_title(f'Pred: {idx_to_class[pred_label]}\nProb: {pred_prob:.3f}', 
                           fontsize=10, color=color, fontweight='bold')
            ax_cam.axis('off')
    
    plt.suptitle(f'{model_name} - Grad-CAM Visualizations', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.show()
