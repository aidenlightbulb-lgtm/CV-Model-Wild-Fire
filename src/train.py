import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, recall_score, f1_score
from tqdm import tqdm

from dataset import WildfireMultiModalDataset, get_transforms
from model import build_model

class FocalLoss(nn.Module):
    """
    Focal Loss to address severe class imbalance (e.g., 622 Fire vs 116 No Fire).
    It down-weights well-classified examples and focuses on hard examples.
    """
    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        """
        alpha: weighting factor for the rare class (Fire)
        gamma: focusing parameter to down-weight easy examples
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs are raw logits
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
        # Calculate probabilities and binary predictions
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).float()
        
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(labels.detach().cpu().numpy())
        
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
    epoch_loss = running_loss / len(dataloader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    
    return epoch_loss, acc, rec, f1

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            
    epoch_loss = running_loss / len(dataloader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    
    return epoch_loss, acc, rec, f1

def main():
    # --- Configuration ---
    num_epochs = 50
    batch_size = 16
    learning_rate = 1e-4
    weights_dir = "../weights"  # Assuming script runs from src/
    
    # Define absolute path to weights dir safely
    current_dir = os.path.dirname(os.path.abspath(__file__))
    weights_dir = os.path.join(current_dir, '..', 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    best_model_path = os.path.join(weights_dir, 'best_model.pt')
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- Data Loading ---
    # TODO: Populate `train_data` and `val_data` with your actual file paths and labels
    # Format expected: [{'rgb_path': 'path/to/img.jpg', 'thermal_path': 'path/to/thermal.tiff', 'label': 1}, ...]
    train_data = [] 
    val_data = []
    
    if len(train_data) == 0:
        print("Please populate train_data and val_data lists in train.py before running.")
        return
        
    train_dataset = WildfireMultiModalDataset(train_data, transform=get_transforms(is_train=True))
    val_dataset = WildfireMultiModalDataset(val_data, transform=get_transforms(is_train=False))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # --- Model, Loss, Optimizer ---
    model = build_model(pretrained=True).to(device)
    
    # Using Focal Loss to handle the class imbalance (622 Fire vs 116 No Fire)
    # Alpha = 0.75 gives more weight to the rare class if it is '1'. Adjust based on which is 1.
    criterion = FocalLoss(alpha=0.75, gamma=2.0, reduction='mean')
    
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)
    
    # --- Training Loop ---
    best_f1 = 0.0
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        train_loss, train_acc, train_rec, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        val_loss, val_acc, val_rec, val_f1 = validate(
            model, val_loader, criterion, device
        )
        
        print(f"Train - Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | Rec: {train_rec:.4f} | F1: {train_f1:.4f}")
        print(f"Val   - Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Rec: {val_rec:.4f} | F1: {val_f1:.4f}")
        
        # Scheduler steps on F1 score
        scheduler.step(val_f1)
        
        # Save best model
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
    main()
