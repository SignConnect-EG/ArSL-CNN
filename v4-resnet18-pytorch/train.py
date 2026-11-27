import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import yaml
from tqdm import tqdm
import os

# Import custom modules
from model import ResNet18Model
from dataset import ArSLDataset, TRAIN_TRANSFORMS, VAL_TRANSFORMS # New imports

def load_yaml_config(yaml_file):
    """Reads the YAML config file to get the number of classes and names."""
    with open(yaml_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config['nc'], config['names']

def train_model(num_epochs=40, batch_size=32, learning_rate=0.0001, yaml_file='data/sign.yaml', patience=5):
    """
    Main training loop for the Arabic Sign Language classification model.
    Includes Transfer Learning, Fine-Tuning, Early Stopping, and LR Scheduler.
    """
    # 1. Initialization
    num_classes, class_names = load_yaml_config(yaml_file)
    
    # CUDA PREFERENCE
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("Image Size: 416x416. Training is optimized for GPU (CUDA).")

    # 2. Data Loading (Using TRAIN_TRANSFORMS and VAL_TRANSFORMS)
    try:
        # Note: Pass TRAIN_TRANSFORMS for training and VAL_TRANSFORMS for validation
        train_dataset = ArSLDataset(data_file='data/train.txt', yaml_file=yaml_file, transform=TRAIN_TRANSFORMS)
        val_dataset = ArSLDataset(data_file='data/val.txt', yaml_file=yaml_file, transform=VAL_TRANSFORMS)
    except Exception as e:
        print(f"Error loading datasets: {e}. Please check file paths and structure.")
        return

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    print(f"Training on {len(train_dataset)} samples, validating on {len(val_dataset)} samples.")

    # 3. Build Model, Criterion, and Optimizer
    model = ResNet18Model(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    model_save_path = 'best_arsl_cnn_model.pth'
    
    # Load previous weights to continue fine-tuning from the best 83.75% result
    # We use a try-except block just in case the file doesn't exist
    if os.path.exists(model_save_path):
        print(f"Loading previous weights from {model_save_path} for fine-tuning...")
        try:
            # Load weights only for safety
            model.load_state_dict(torch.load(model_save_path, map_location=device, weights_only=True))
        except Exception as e:
            print(f"Error loading model weights: {e}. Starting training from scratch.")
        
    # Only optimize parameters that are unfrozen (Layer 3, Layer 4, and FC)
    # Using the lower learning rate (0.0001) for stable fine-tuning
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
    
    # Learning Rate Scheduler: Reduces LR by 50% if accuracy does not improve for 3 epochs
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    
    # Early Stopping variables
    best_accuracy = 0.0
    epochs_no_improve = 0
    
    # 4. Training Loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [TRAIN]"):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_dataset)
        
        # 5. Validation
        model.eval()
        correct = 0
        total = 0
        validation_loss = 0.0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [VALID]"):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                v_loss = criterion(outputs, labels)
                validation_loss += v_loss.item() * images.size(0)
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        epoch_accuracy = 100 * correct / total
        validation_loss /= len(val_dataset)
        
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {epoch_loss:.4f} | Val Loss: {validation_loss:.4f} | Val Accuracy: {epoch_accuracy:.2f}%")
        
        # Update learning rate scheduler based on validation accuracy
        scheduler.step(epoch_accuracy)
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.2e}")

        # 6. Early Stopping and Save Best Model
        if epoch_accuracy > best_accuracy:
            # Important: We must update the initial best_accuracy in case we start from scratch
            if epoch_accuracy > 0.0:
                best_accuracy = epoch_accuracy
            
            epochs_no_improve = 0
            torch.save(model.state_dict(), model_save_path)
            print(f"--- Model saved! New best accuracy: {best_accuracy:.2f}% ---")
        else:
            epochs_no_improve += 1
            print(f"Validation accuracy did not improve. Patience left: {patience - epochs_no_improve}")
            if epochs_no_improve >= patience:
                print("\nEarly stopping triggered!")
                break

    print(f"\nTraining finished! Best Validation Accuracy: {best_accuracy:.2f}%")

if __name__ == '__main__':
    # Setting number of epochs to 40 for ample fine-tuning time
    train_model(num_epochs=40, batch_size=32, learning_rate=0.0001, yaml_file='data/sign.yaml', patience=5)
