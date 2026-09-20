import os
import cv2
import torch
import tifffile
import numpy as np
import random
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
    Includes thermal dropout to ensure the model doesn't over-rely on thermal data.
    """
    def __init__(self, data_list, transform=None, rgb_transform=None, is_train=False):
        """
        data_list: List of dicts, e.g.,
            [{'rgb_path': '...', 'thermal_path': '...' or None, 'label': 1 or 0}]
        transform: 4-channel spatial augmentations (Flips, Affine).
        rgb_transform: 3-channel photometric augmentations (SunFlare, Fog, ColorJitter).
        is_train: Boolean to enable training-specific behaviors like thermal dropout.
        """
        self.data_list = data_list
        self.transform = transform
        self.rgb_transform = rgb_transform
        self.is_train = is_train
        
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
        
        # 2. Letterbox RGB to exactly 640x512 (W=640, H=512)
        rgb = letterbox_image(rgb, target_size=(512, 640))

        # 3. Apply RGB-only photometric augmentations (Sun Flare, Fog, Color Jitter, Brightness)
        # Applied BEFORE stacking thermal, simulating glare/fog on RGB imagery
        if self.rgb_transform is not None:
            augmented_rgb = self.rgb_transform(image=rgb)
            rgb = augmented_rgb['image']

        # 4. Load or Create Thermal
        thermal_path = item.get('thermal_path')
        # Thermal Dropout: During training, randomly zero out thermal 30% of the time
        # This forces the network to learn robust visual fire features rather than relying solely on heat
        use_thermal = thermal_path is not None and os.path.exists(thermal_path)
        if self.is_train and use_thermal and random.random() < 0.3:
            use_thermal = False

        if use_thermal:
            # FLAME 3 Dataset
            thermal = tifffile.imread(thermal_path)
            # Clip at 500C and normalize to 0.0 - 1.0
            thermal = np.clip(thermal, 0.0, 500.0) / 500.0
            thermal = thermal.astype(np.float32)
        else:
            # Missing thermal or thermal dropout
            thermal = np.zeros(rgb.shape[:2], dtype=np.float32)
            
        # Ensure thermal is 2D, then expand to 3D for concatenation
        if len(thermal.shape) == 2:
            thermal = np.expand_dims(thermal, axis=-1)
            
        thermal = letterbox_image(thermal, target_size=(512, 640))
            
        # 5. Stack to 4 channels
        # Normalize RGB to 0.0 - 1.0 as float32 to match Thermal range
        rgb = rgb.astype(np.float32) / 255.0
        
        # Concatenate into [R, G, B, Thermal]
        image_4c = np.concatenate([rgb, thermal], axis=-1) # Shape: (512, 640, 4)
        
        # 6. Apply 4-channel Spatial Augmentations (Albumentations natively supports 4 channels)
        if self.transform is not None:
            augmented = self.transform(image=image_4c)
            image_4c = augmented['image']
        else:
            image_4c = np.transpose(image_4c, (2, 0, 1))
            image_4c = torch.from_numpy(image_4c)
            
        # Return 4-channel tensor and label
        return image_4c, torch.tensor([label], dtype=torch.float32)

def get_rgb_transforms(is_train=True):
    """
    Photometric & atmospheric augmentations specifically targeting
    sun glare, atmospheric fog/haze, and lighting variation.
    """
    if is_train:
        return A.Compose([
            # Simulates sun glare and bright reflections
            A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), angle_range=(0, 1), p=0.35),
            # Simulates fog and smoke-like haze
            A.RandomFog(alpha_coef=0.08, fog_coef_range=(0.2, 0.5), p=0.35),
            # Prevents overfitting to warm or bright hues
            A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.1, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.4),
        ])
    return None

def get_transforms(is_train=True):
    """
    Returns 4-channel spatial augmentations for train and validation.
    Synchronized across RGB + Thermal.
    """
    if is_train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.0625, 0.0625), rotate=(-15, 15), p=0.5, cval=0),
            ToTensorV2() # Converts HWC to CHW and creates torch Tensor
        ])
    else:
        return A.Compose([
            ToTensorV2()
        ])
