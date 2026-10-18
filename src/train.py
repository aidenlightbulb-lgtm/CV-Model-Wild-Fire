import os  # File and directory operations
import glob  # Finding image files matching patterns
import random  # Shuffling dataset splits reproducibly
import torch  # Core PyTorch library
import torch.nn as nn  # Neural network modules
import torch.nn.functional as F  # Activation and loss functions
import torch.optim as optim  # Optimizers and learning rate schedulers
from torch.utils.data import DataLoader  # Batching and shuffling data
from sklearn.metrics import accuracy_score, recall_score, f1_score  # Evaluation metrics
from tqdm import tqdm  # Terminal progress bars

from dataset import WildfireMultiModalDataset, get_transforms, get_rgb_transforms  # Custom dataset and augmentations
from model import build_model  # 4-channel ResNet-18 model builder

class FocalLoss(nn.Module):
    """
    Focal Loss to address class imbalance.
    It down-weights well-classified examples and focuses on hard examples.
    """
    def __init__(self, alpha=0.55, gamma=2.0, reduction='mean'):
        """
        alpha: balanced weighting factor (0.55 prevents excessive false alarms from glare/fog)
        gamma: focusing parameter to down-weight easy examples
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # Class balance weight
        self.gamma = gamma  # Hard-example focusing strength
        self.reduction = reduction  # How to combine batch losses ('mean', 'sum', or 'none')

    def forward(self, inputs, targets):
        # inputs are raw logits (unscaled scores from the model)
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)  # Probability assigned to the correct class (closer to 1 = easier)
        # Reduce loss weight for easy examples (where pt is near 1) so training focuses on mistakes
        focal_loss = self.alpha * (1 - pt)**self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()  # Return average loss across the batch
        elif self.reduction == 'sum':
            return focal_loss.sum()  # Return total loss across the batch
        return focal_loss  # Return unreduced per-sample loss

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Runs one full pass of training over the training dataset."""
    model.train()  # Enable training mode (activates dropout and batch norm updates)
    running_loss = 0.0  # Accumulates total loss across all batches
    all_preds = []  # Stores predicted classes (0 or 1) for metric calculation
    all_targets = []  # Stores true labels (0 or 1) for metric calculation
    
    # Loop over batches with a progress bar
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)  # Move batch to GPU/CPU
        
        optimizer.zero_grad()  # Clear gradients from the previous batch
        
        # Forward pass: get raw predictions and compute loss
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass: compute gradients and update model weights
        loss.backward()
        optimizer.step()
        
        # Multiply mean batch loss by batch size to track exact total loss
        running_loss += loss.item() * images.size(0)
        
        # Calculate probabilities (0.0 - 1.0) and binary predictions (0 or 1)
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).float()
        
        # Save predictions and true labels on CPU for scikit-learn metrics
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(labels.detach().cpu().numpy())
        
        # Show current batch loss on the progress bar
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
    # Compute average loss and classification metrics for the whole epoch
    epoch_loss = running_loss / len(dataloader.dataset)
    acc = accuracy_score(all_targets, all_preds)  # Overall percentage of correct predictions
    rec = recall_score(all_targets, all_preds, zero_division=0)  # Percentage of actual fires caught
    f1 = f1_score(all_targets, all_preds, zero_division=0)  # Harmonic balance of precision and recall
    
    return epoch_loss, acc, rec, f1

def validate(model, dataloader, criterion, device):
    """Evaluates the model on the validation dataset without updating weights."""
    model.eval()  # Set model to evaluation mode
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    # Disable gradient calculation to save memory and speed up validation
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)  # Move batch to GPU/CPU
            
            # Forward pass only
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            
            # Convert raw scores to probabilities and binary 0/1 predictions
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            
    # Calculate validation loss and metrics across all validation samples
    epoch_loss = running_loss / len(dataloader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    
    return epoch_loss, acc, rec, f1

def main():
    # --- Configuration ---
    num_epochs = 10  # Total number of training passes over the dataset
    batch_size = 16  # Number of images processed per step
    learning_rate = 1e-4  # Step size for weight updates
    weights_dir = "../weights"  # Assuming script runs from src/
    
    # Define absolute path to weights dir safely
    current_dir = os.path.dirname(os.path.abspath(__file__))
    weights_dir = os.path.join(current_dir, '..', 'weights')
    os.makedirs(weights_dir, exist_ok=True)  # Create weights folder if it doesn't exist
    best_model_path = os.path.join(weights_dir, 'best_model.pt')  # Where to save the best model
    
    # Use NVIDIA GPU (cuda) if available, otherwise fall back to CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- Data Loading ---
    def scan_flame3(base_dir, label):
        """Pairs RGB (.jpg) and Thermal (.tiff) images from a FLAME 3 folder."""
        data = []
        if not os.path.exists(base_dir):
            return data
        # Recursively find all JPG and TIFF files
        rgb_files = glob.glob(os.path.join(base_dir, '**', '*.jpg'), recursive=True)
        tiff_files = glob.glob(os.path.join(base_dir, '**', '*.tiff'), recursive=True)
        
        # Match by filename without extension (e.g., "00001" -> full path to "00001.TIFF")
        tiff_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in tiff_files}
        
        # Pair each RGB image with its matching thermal TIFF image
        for rgb_path in rgb_files:
            base = os.path.splitext(os.path.basename(rgb_path))[0]
            if base in tiff_dict:
                data.append({'rgb_path': rgb_path, 'thermal_path': tiff_dict[base], 'label': label})
        return data

    def scan_wildfire(base_dir):
        """Finds RGB-only images from The Wildfire Dataset and infers labels from folder names."""
        data = []
        if not os.path.exists(base_dir):
            return data
        
        # Find all .jpg and .png images recursively
        files = glob.glob(os.path.join(base_dir, '**', '*.jpg'), recursive=True) + \
                glob.glob(os.path.join(base_dir, '**', '*.png'), recursive=True)
                
        for f in files:
            path_lower = f.lower()
            # Folder name tells us if it's a "no fire" (0) or "fire" (1) image
            if 'no_fire' in path_lower or 'nofire' in path_lower or 'nowildfire' in path_lower:
                label = 0
            else:
                label = 1
            data.append({'rgb_path': f, 'thermal_path': None, 'label': label})
        return data

    # 1. Load FLAME 3 and split (80% train, 20% val)
    flame3_fire_dir = os.path.join('FLAME 3 CV Dataset (Sycan Marsh)', 'Fire')
    flame3_no_fire_dir = os.path.join('FLAME 3 CV Dataset (Sycan Marsh)', 'No Fire')
    if not os.path.exists(flame3_no_fire_dir):
        flame3_no_fire_dir = os.path.join('FLAME 3 CV Dataset (Sycan Marsh)', 'No_Fire')

    flame3_fire = scan_flame3(flame3_fire_dir, label=1)  # Load FLAME 3 fire pairs
    flame3_no_fire = scan_flame3(flame3_no_fire_dir, label=0)  # Load FLAME 3 non-fire pairs
    
    # Combine and shuffle FLAME 3 with a fixed seed so the train/val split is reproducible
    flame3_all = flame3_fire + flame3_no_fire
    random.seed(42)
    random.shuffle(flame3_all)
    
    # Split 80% for training, 20% for validation
    split_idx = int(0.8 * len(flame3_all))
    flame3_train = flame3_all[:split_idx]
    flame3_val = flame3_all[split_idx:]
    
    # 2. Load Wildfire Dataset (already split into train and val folders)
    wildfire_train = scan_wildfire(os.path.join('the_wildfire_dataset_2n_version', 'train'))
    wildfire_val = scan_wildfire(os.path.join('the_wildfire_dataset_2n_version', 'val'))
    
    # 3. Combine datasets (FLAME 3 + Wildfire Dataset)
    train_data = flame3_train + wildfire_train
    val_data = flame3_val + wildfire_val
    
    print(f"Found {len(train_data)} training samples and {len(val_data)} validation samples.")
    print(f"  FLAME 3: {len(flame3_fire)} Fire, {len(flame3_no_fire)} No Fire")
    
    # Stop early if no images were found on disk
    if len(train_data) == 0:
        print("Warning: No training data found. Please check data paths.")
        return
        
    # Create PyTorch Datasets (training includes random augmentations and thermal dropout)
    train_dataset = WildfireMultiModalDataset(
        train_data, 
        transform=get_transforms(is_train=True),
        rgb_transform=get_rgb_transforms(is_train=True),
        is_train=True
    )
    val_dataset = WildfireMultiModalDataset(
        val_data, 
        transform=get_transforms(is_train=False),
        rgb_transform=None,
        is_train=False
    )
    
    # Create DataLoaders to feed batches of images into the model
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    
    # --- Model, Loss, Optimizer ---
    model = build_model(pretrained=True).to(device)  # Build pretrained 4-channel ResNet-18
    
    # Using Focal Loss with alpha=0.55 to prevent false alarms from bright sun glare/fog
    criterion = FocalLoss(alpha=0.55, gamma=2.0, reduction='mean')
    
    # AdamW optimizer updates model weights; ReduceLROnPlateau halves learning rate if F1 stalls
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    # --- Training Loop ---
    best_f1 = 0.0  # Track highest validation F1 score seen so far
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train for one epoch
        train_loss, train_acc, train_rec, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Evaluate on validation set
        val_loss, val_acc, val_rec, val_f1 = validate(
            model, val_loader, criterion, device
        )
        
        # Print training and validation metrics for this epoch
        print(f"Train - Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | Rec: {train_rec:.4f} | F1: {train_f1:.4f}")
        print(f"Val   - Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Rec: {val_rec:.4f} | F1: {val_f1:.4f}")
        
        # Scheduler steps on F1 score (lowers learning rate if validation F1 stops improving)
        scheduler.step(val_f1)
        
        # Save best model checkpoint whenever validation F1 improves
        if val_f1 > best_f1:
            best_f1 = val_f1
            print(f"New best F1 score: {best_f1:.4f}. Saving model to {best_model_path}")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1,
            }, best_model_path)

if __name__ == "__main__":
    main()  # Start training when script is run directly
