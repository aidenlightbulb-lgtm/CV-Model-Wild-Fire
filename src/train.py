import os  # File and directory operations
import glob  # Finding image files matching patterns
import random  # Shuffling dataset splits reproducibly
import torch  # Core PyTorch library
import torch.nn as nn  # Neural network modules
import torch.nn.functional as F  # Activation and loss functions
import torch.optim as optim  # Optimizers and learning rate schedulers
from torch.utils.data import DataLoader  # Batching and shuffling data
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score  # Evaluation metrics
from tqdm import tqdm  # Terminal progress bars

from dataset import WildfireMultiModalDataset, get_transforms, get_rgb_transforms  # Custom dataset and augmentations
from model import build_model  # 4-channel YOLOv7-tiny model builder

class FocalLoss(nn.Module):
    """
    Focal Loss to address class imbalance and hard negative examples.
    Down-weights well-classified examples and applies class-dependent alpha_t weighting.
    """
    def __init__(self, alpha=0.55, gamma=2.0, reduction='mean'):
        """
        alpha: weighting factor for the positive (fire=1) class; (1 - alpha) weights negative (no_fire=0)
        gamma: focusing parameter to down-weight easy examples
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # Positive class balance weight
        self.gamma = gamma  # Hard-example focusing strength
        self.reduction = reduction  # How to combine batch losses ('mean', 'sum', or 'none')

    def forward(self, inputs, targets):
        # inputs are raw logits (unscaled scores from the model)
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)  # Probability assigned to the correct class (closer to 1 = easier)
        # Compute class-dependent alpha_t: alpha for targets==1 (Fire), (1 - alpha) for targets==0 (No Fire)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        # Reduce loss weight for easy examples (where pt is near 1) so training focuses on hard mistakes
        focal_loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce_loss
        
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
    prec = precision_score(all_targets, all_preds, zero_division=0)  # Percentage of fire alerts that were real
    rec = recall_score(all_targets, all_preds, zero_division=0)  # Percentage of actual fires caught
    f1 = f1_score(all_targets, all_preds, zero_division=0)  # Harmonic balance of precision and recall
    
    return epoch_loss, acc, prec, rec, f1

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
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    
    return epoch_loss, acc, prec, rec, f1

def scan_flame3(base_dir, label):
    """
    Pairs spatially aligned RGB (RGB/Corrected FOV/*.JPG) and Thermal (Thermal/Celsius TIFF/*.TIFF)
    images from a FLAME 3 folder.
    Avoids loading unaligned RGB/Raw or Thermal/Raw JPG pseudocolor images into the RGB channels.
    Returns samples sorted chronologically by frame number to prevent temporal data leakage when splitting.
    """
    data = []
    if not os.path.exists(base_dir):
        return data

    # Prefer the FOV-corrected RGB directory (512x640, homography-aligned with the thermal camera)
    corrected_rgb_dir = os.path.join(base_dir, 'RGB', 'Corrected FOV')
    if os.path.exists(corrected_rgb_dir):
        rgb_files = sorted(glob.glob(os.path.join(corrected_rgb_dir, '*.jpg')) +
                           glob.glob(os.path.join(corrected_rgb_dir, '*.JPG')))
    else:
        # Fallback: scan RGB subfolder only (never Thermal/Raw JPG)
        rgb_dir = os.path.join(base_dir, 'RGB')
        search_root = rgb_dir if os.path.exists(rgb_dir) else base_dir
        rgb_files = sorted(glob.glob(os.path.join(search_root, '**', '*.jpg'), recursive=True))

    # Deduplicate case-insensitive matches on Windows while preserving sorted order
    seen_rgb = set()
    unique_rgb_files = []
    for p in rgb_files:
        norm_p = os.path.normcase(os.path.abspath(p))
        if norm_p not in seen_rgb:
            seen_rgb.add(norm_p)
            unique_rgb_files.append(p)

    # Locate radiometric Celsius TIFF files
    tiff_files = glob.glob(os.path.join(base_dir, '**', '*.tiff'), recursive=True) + \
                 glob.glob(os.path.join(base_dir, '**', '*.TIFF'), recursive=True)
    tiff_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in tiff_files}

    # Pair each FOV-corrected RGB image with its matching thermal TIFF image
    for rgb_path in unique_rgb_files:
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
            
    for f in sorted(files):
        parent_folder = os.path.basename(os.path.dirname(f)).lower()
        # Folder name tells us if it's a "no fire" (0) or "fire" (1) image
        if 'no_fire' in parent_folder or 'nofire' in parent_folder or 'nowildfire' in parent_folder:
            label = 0
        else:
            label = 1
        data.append({'rgb_path': f, 'thermal_path': None, 'label': label})
    return data

def main():
    # --- Configuration ---
    num_epochs = 15  # Total number of training passes over the dataset
    batch_size = 16  # Number of images processed per step
    learning_rate = 2e-4  # Step size for weight updates
    num_workers = 4  # Parallel CPU workers for fast image loading & augmentation
    
    # Define absolute paths to project root and weights dir safely (works from any working directory)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, '..'))
    weights_dir = os.path.join(project_root, 'weights')
    os.makedirs(weights_dir, exist_ok=True)  # Create weights folder if it doesn't exist
    best_model_path = os.path.join(weights_dir, 'best_model.pt')  # Where to save the best model
    
    # Use NVIDIA GPU (cuda) if available, otherwise fall back to CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load FLAME 3 and split chronologically (first 80% train, last 20% val per class)
    # Contiguous sequence splitting prevents adjacent video frames and duplicate scenes from leaking into validation
    flame3_root = os.path.join(project_root, 'FLAME 3 CV Dataset (Sycan Marsh)')
    flame3_fire_dir = os.path.join(flame3_root, 'Fire')
    flame3_no_fire_dir = os.path.join(flame3_root, 'No Fire')
    if not os.path.exists(flame3_no_fire_dir):
        flame3_no_fire_dir = os.path.join(flame3_root, 'No_Fire')

    flame3_fire = scan_flame3(flame3_fire_dir, label=1)  # 622 aligned Fire RGB+Thermal pairs
    flame3_no_fire = scan_flame3(flame3_no_fire_dir, label=0)  # 116 aligned No-Fire RGB+Thermal pairs
    
    fire_split = int(0.8 * len(flame3_fire))
    nofire_split = int(0.8 * len(flame3_no_fire))
    
    flame3_train = flame3_fire[:fire_split] + flame3_no_fire[:nofire_split]
    flame3_val = flame3_fire[fire_split:] + flame3_no_fire[nofire_split:]
    
    # 2. Load Wildfire Dataset (already split into train and val folders)
    wildfire_root = os.path.join(project_root, 'the_wildfire_dataset_2n_version')
    wildfire_train = scan_wildfire(os.path.join(wildfire_root, 'train'))
    wildfire_val = scan_wildfire(os.path.join(wildfire_root, 'val'))
    
    # 3. Combine datasets (FLAME 3 + Wildfire Dataset)
    train_data = flame3_train + wildfire_train
    val_data = flame3_val + wildfire_val
    
    print(f"Found {len(train_data)} training samples and {len(val_data)} validation samples.")
    print(f"  FLAME 3 (FOV-Corrected Pairs): {len(flame3_fire)} Fire, {len(flame3_no_fire)} No Fire "
          f"(Train: {len(flame3_train)}, Val: {len(flame3_val)})")
    print(f"  The Wildfire Dataset (RGB)   : Train: {len(wildfire_train)}, Val: {len(wildfire_val)}")
    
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
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    
    # --- Model, Loss, Optimizer ---
    model = build_model(pretrained=True).to(device)  # Build pretrained 4-channel YOLOv7-tiny
    
    # Using Focal Loss with alpha=0.55 to prevent false alarms from bright sun glare/fog
    criterion = FocalLoss(alpha=0.55, gamma=2.0, reduction='mean')
    
    # AdamW optimizer with cosine annealing smoothly decays learning rate over training
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    
    # --- Training Loop ---
    best_f1 = 0.0  # Track highest validation F1 score seen so far
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train for one epoch
        train_loss, train_acc, train_prec, train_rec, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Evaluate on validation set
        val_loss, val_acc, val_prec, val_rec, val_f1 = validate(
            model, val_loader, criterion, device
        )
        
        # Print training and validation metrics for this epoch
        print(f"Train - Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | Prec: {train_prec:.4f} | Rec: {train_rec:.4f} | F1: {train_f1:.4f}")
        print(f"Val   - Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f} | F1: {val_f1:.4f}")
        
        # Step cosine learning rate scheduler at the end of each epoch
        scheduler.step()
        
        # Save best model checkpoint whenever validation F1 improves
        if val_f1 > best_f1:
            best_f1 = val_f1
            print(f"New best F1 score: {best_f1:.4f}. Saving model to {best_model_path}")
            torch.save({
                'arch': 'yolov7-tiny',
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1,
            }, best_model_path)

if __name__ == "__main__":
    main()  # Start training when script is run directly
