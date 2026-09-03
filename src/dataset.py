import os
import cv2
import torch
import tifffile
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

def letterbox_image(img, target_size=(512, 640)):
    """
    Resizes and pads the image to match the target_size (H, W).
    img: numpy array of shape (H, W, C)
    target_size: (H, W) -> (512, 640)
    """
    h, w = img.shape[:2]
    th, tw = target_size
    
    if h == th and w == tw:
        return img
        
    scale = min(tw / w, th / h)
    new_w, new_h = int(w * scale), int(h * scale)
    
    # Resize image (cv2.resize expects W, H)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if len(resized.shape) == 2:
        resized = np.expand_dims(resized, axis=-1)
        
    # Pad to target size
    top = (th - new_h) // 2
    bottom = th - new_h - top
    left = (tw - new_w) // 2
    right = tw - new_w - left
    
    # Pad with zeros
    pad_width = ((top, bottom), (left, right), (0, 0))
    padded = np.pad(resized, pad_width, mode='constant', constant_values=0)
    
    return padded

class WildfireMultiModalDataset(Dataset):
    """
    A unified dataset loader for FLAME 3 and The Wildfire Dataset.
    Loads 4-channel images: [R, G, B, Thermal].
    Thermal is normalized to 0.0 - 1.0 (clipped at 500C).
    For Wildfire Dataset (no thermal), a dummy zero-channel is appended.
    """
    def __init__(self, data_list, transform=None):
        """
        data_list: List of dicts, e.g.,
            [{'rgb_path': '...', 'thermal_path': '...' or None, 'label': 1 or 0}]
        transform: Albumentations compose object.
        """
        self.data_list = data_list
        self.transform = transform
        
    def __len__(self):
        return len(self.data_list)
        
    def __getitem__(self, idx):
        item = self.data_list[idx]
        label = item['label']
        
        # 1. Load RGB
        rgb_path = item['rgb_path']
        rgb = cv2.imread(rgb_path)
        if rgb is None:
            raise FileNotFoundError(f"Could not read RGB image: {rgb_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB) # Shape: (H, W, 3)
        
        # 2. Load or Create Thermal
        thermal_path = item.get('thermal_path')
        if thermal_path is not None and os.path.exists(thermal_path):
            # FLAME 3 Dataset
            # Read the thermal TIFF containing raw per-pixel Celsius readings
            thermal = tifffile.imread(thermal_path)
            # Clip at 500C and normalize to 0.0 - 1.0
            thermal = np.clip(thermal, 0.0, 500.0) / 500.0
            thermal = thermal.astype(np.float32)
        else:
            # The Wildfire Dataset (or missing thermal)
            # Dummy zero-filled channel to represent missing thermal input
            thermal = np.zeros(rgb.shape[:2], dtype=np.float32)
            
        # Ensure thermal is 2D, then expand to 3D for concatenation
        if len(thermal.shape) == 2:
            thermal = np.expand_dims(thermal, axis=-1)
            
        # 3. Stack to 4 channels
        # Normalize RGB to 0.0 - 1.0 as float32 to match Thermal range
        rgb = rgb.astype(np.float32) / 255.0
        
        # Concatenate into [R, G, B, Thermal]
        image_4c = np.concatenate([rgb, thermal], axis=-1) # Shape: (H, W, 4)
        
        # 4. Letterbox to exactly 640x512 (W=640, H=512)
        image_4c = letterbox_image(image_4c, target_size=(512, 640))
        
        # 5. Apply Augmentations (Albumentations natively supports 4+ channels)
        if self.transform is not None:
            augmented = self.transform(image=image_4c)
            image_4c = augmented['image']
        else:
            # Manual ToTensor if no transform provided
            image_4c = np.transpose(image_4c, (2, 0, 1))
            image_4c = torch.from_numpy(image_4c)
            
        # Return 4-channel tensor and label
        # Label is FloatTensor for BCEWithLogitsLoss
        return image_4c, torch.tensor([label], dtype=torch.float32)

def get_transforms(is_train=True):
    """
    Returns albumentations transforms for train and validation.
    The geometric augmentations are synchronized across all 4 channels automatically.
    """
    if is_train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.0625, 
                scale_limit=0.1, 
                rotate_limit=15, 
                p=0.5, 
                border_mode=cv2.BORDER_CONSTANT, 
                value=0
            ),
            ToTensorV2() # Converts HWC to CHW and creates torch Tensor
        ])
    else:
        return A.Compose([
            ToTensorV2()
        ])
