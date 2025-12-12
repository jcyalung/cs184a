import os
from torchvision import transforms
from sklearn.model_selection import train_test_split
from src.constants import BATCH_SIZE, IMG_SIZE, NUM_CLASSES
import torch
import matplotlib.pyplot as plt


def get_data(data_dir):
    classes = sorted(os.listdir(data_dir))
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
    idx_to_class = {i: cls_name for cls_name, i in class_to_idx.items()}

    train_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),

        # flips and rotations
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20, fill=240),

        # color augments
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),

        # blurring
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0))
        ], p=0.5),

        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    all_image_paths = []
    all_labels = []

    for cls_name in classes:
        cls_folder = os.path.join(data_dir, cls_name)
        for img_name in os.listdir(cls_folder):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.tif')):
                all_image_paths.append(os.path.join(cls_folder, img_name))
                all_labels.append(class_to_idx[cls_name])

    train_paths, test_paths, train_labels, test_labels = train_test_split(
        all_image_paths, all_labels, 
        test_size=0.25, 
        stratify=all_labels, 
        random_state=42
    )

    print(f"Total Images: {len(all_image_paths)}")
    print(f"Training Images: {len(train_paths)}")
    print(f"Testing Images: {len(test_paths)}")

    return train_paths, test_paths, train_labels, test_labels, test_transforms, train_transforms, idx_to_class

def show_one_per_class(dataset, idx_to_class):
    """
    Finds one image of each class in the dataset and plots them.
    Includes un-normalization to make images visible again.
    """
    found_examples = {}
    
    for img, label in dataset:
        label_idx = label.item() if torch.is_tensor(label) else label
        
        if label_idx not in found_examples:
            found_examples[label_idx] = img

        if len(found_examples) == 5:
            break

    fig, axes = plt.subplots(1, 5, figsize=(20, 5))
    
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    for i in range(5):
        if i in found_examples:
            tensor_img = found_examples[i]
            
            display_img = tensor_img * std + mean
            display_img = display_img.clamp(0, 1)
            
            display_img = display_img.permute(1, 2, 0).numpy()
            
            axes[i].imshow(display_img)
            axes[i].set_title(f"Augmented: {idx_to_class[i]}")
            axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()
