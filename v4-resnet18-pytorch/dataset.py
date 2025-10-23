import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import yaml

# --- TRANSFORMS FOR TRAINING (WITH AUGMENTATION) ---
TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((416, 416)), 
    # Augmentation: Randomly rotate the image by a small angle
    transforms.RandomRotation(degrees=15), 
    # Augmentation: Randomly flip the image horizontally (useful for signs)
    transforms.RandomHorizontalFlip(), 
    # Augmentation: Adjust brightness and contrast slightly
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(), 
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
])

# --- TRANSFORMS FOR VALIDATION (NO AUGMENTATION) ---
VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((416, 416)), 
    transforms.ToTensor(), 
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
])

class ArSLDataset(Dataset):
    """
    Custom Dataset class for loading Arabic Sign Language (ArSL) data.
    """
    def __init__(self, data_file, yaml_file, transform):
        """
        Initializes the dataset object.
        :param data_file: Path to the images list file (e.g., 'data/train.txt')
        :param yaml_file: Path to the class configuration file (e.g., 'data/sign.yaml')
        :param transform: Image transformations to apply
        """
        self.data_dir = os.path.dirname(data_file)
        self.image_paths = []
        self.labels = []
        self.transform = transform
        
        # 1. Read class names from YAML file
        with open(yaml_file, 'r', encoding='utf-8') as f:
            yaml_content = yaml.safe_load(f)
        
        self.class_names = yaml_content['names']
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        # 2. Read image paths and corresponding labels from the .txt file
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                full_path = line.strip()
                
                found_name = 'unknown'
                for name in self.class_names:
                    if f'_{name}_' in full_path:
                        found_name = name
                        break

                if found_name != 'unknown' and found_name in self.class_to_idx:
                    self.image_paths.append(full_path)
                    self.labels.append(self.class_to_idx[found_name])
                else:
                    print(f"Warning: Could not find class for image: {full_path}. Skipping.")
        
        self.labels = [label for label in self.labels if label is not None]
        
    def __len__(self):
        """Returns the total number of samples."""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """Retrieves the image and its corresponding label."""
        img_path = self.image_paths[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            
            label = self.labels[idx]
            return image, label
        except Exception as e:
            # Note: Expected size must match the transforms' output size (416x416)
            print(f"Error loading image {img_path}: {e}. Returning dummy data.")
            return torch.zeros((3, 416, 416)), 0

# Example Usage (optional)
if __name__ == '__main__':
    try:
        train_dataset = ArSLDataset(data_file='data/train.txt', yaml_file='data/sign.yaml', transform=TRAIN_TRANSFORMS)
        print(f"Total training samples (with augmentation): {len(train_dataset)}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
