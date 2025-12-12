import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import torch

def plot_confusion_matrix(y_true, y_pred, class_names, model_name="Model", figsize=(10, 8)):
    """
    Plot a confusion matrix with better visualization.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'}, ax=axes[0])
    axes[0].set_title(f'{model_name} - Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('True Label', fontsize=12)
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Proportion'}, ax=axes[1])
    axes[1].set_title(f'{model_name} - Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('True Label', fontsize=12)
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n{classification_report(y_true, y_pred, target_names=class_names)}")
    
    return cm

def plot_sample_predictions(model, dataloader, device, idx_to_class, num_samples=8, 
                            figsize=(16, 10), model_name="Model"):
    """
    Plot sample predictions from the model.
    
    Args:
        model: Trained model
        dataloader: DataLoader containing images
        device: Device to run inference on
        idx_to_class: Dictionary mapping class indices to class names
        num_samples: Number of samples to display (default: 8)
        figsize: Figure size tuple (default: (16, 10))
        model_name: Name of the model for title (default: "Model")
    
    Returns:
        None (displays plot)
    """
    model.eval()
    
    # Collect samples
    samples = []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            for i in range(inputs.size(0)):
                if len(samples) >= num_samples:
                    break
                
                img = inputs[i].cpu()
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                img = img * std + mean
                img = img.clamp(0, 1)
                img_np = img.permute(1, 2, 0).numpy()
                
                true_label = labels[i].item()
                pred_label = preds[i].item()
                pred_prob = probs[i][pred_label].item()
                
                samples.append({
                    'image': img_np,
                    'true_label': true_label,
                    'pred_label': pred_label,
                    'pred_prob': pred_prob,
                    'all_probs': probs[i].cpu().numpy()
                })
            
            if len(samples) >= num_samples:
                break
    
    cols = 4
    rows = (num_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    axes_flat = axes.flatten()
    
    for idx, sample in enumerate(samples):
        ax = axes_flat[idx]
        
        ax.imshow(sample['image'])
        
        is_correct = sample['true_label'] == sample['pred_label']
        color = 'green' if is_correct else 'red'
        
        true_name = idx_to_class[sample['true_label']]
        pred_name = idx_to_class[sample['pred_label']]
        title = f"True: {true_name}\nPred: {pred_name}\nConf: {sample['pred_prob']:.3f}"
        
        ax.set_title(title, fontsize=10, color=color, fontweight='bold')
        ax.axis('off')
    
    for idx in range(len(samples), len(axes_flat)):
        axes_flat[idx].axis('off')
    
    plt.suptitle(f'{model_name} - Sample Predictions', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.show()

def plot_class_distribution(labels, class_names, title="Class Distribution", 
                           figsize=(10, 6), show_percentages=True):
    """
    Plot the distribution of classes in a dataset.
    
    Args:
        labels: List or array of class labels (integers)
        class_names: List of class names corresponding to label indices
        title: Title for the plot (default: "Class Distribution")
        figsize: Figure size tuple (default: (10, 6))
        show_percentages: Whether to show percentages on bars (default: True)
    
    Returns:
        None (displays plot)
    """
    # Count occurrences of each class
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    # Create a dictionary mapping class names to counts
    class_counts = {class_names[label]: counts[i] for i, label in enumerate(unique_labels)}
    
    # Sort by class name for consistent ordering
    sorted_classes = sorted(class_counts.keys())
    sorted_counts = [class_counts[cls] for cls in sorted_classes]
    
    # Calculate percentages
    total = sum(sorted_counts)
    percentages = [count / total * 100 for count in sorted_counts]
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create bar plot
    bars = ax.bar(sorted_classes, sorted_counts, color='steelblue', edgecolor='navy', alpha=0.7)
    
    # Add percentage labels on bars if requested
    if show_percentages:
        for bar, pct in zip(bars, percentages):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}\n({pct:.1f}%)',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Customize plot
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_xticklabels(sorted_classes, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add total count text
    ax.text(0.98, 0.98, f'Total: {total} samples', 
           transform=ax.transAxes, fontsize=11,
           verticalalignment='top', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()
    
    # Print summary statistics
    print(f"\nClass Distribution Summary:")
    print(f"  Total samples: {total}")
    print(f"  Number of classes: {len(sorted_classes)}")
    print(f"\n  Per-class counts:")
    for cls, count, pct in zip(sorted_classes, sorted_counts, percentages):
        print(f"    {cls:20s}: {count:4d} ({pct:5.2f}%)")
    print()
