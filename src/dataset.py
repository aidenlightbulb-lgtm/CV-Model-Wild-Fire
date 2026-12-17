import os  # File path and directory checks
import cv2  # OpenCV for loading and resizing RGB images
import torch  # PyTorch tensors
import tifffile  # Reading 16-bit/32-bit thermal TIFF images
import numpy as np  # Fast array math and padding
import random  # Random numbers for thermal dropout
from torch.utils.data import Dataset  # Base class for PyTorch datasets
import albumentations as A  # Fast image augmentation library
from albumentations.pytorch import ToTensorV2  # Converts numpy arrays to PyTorch tensors

def resize_to_fit(img, target_size=(512, 640)):
    """
    Proportionally resizes an image to fit within target_size (H, W) without adding padding.
    """
    h, w = img.shape[:2]
    th, tw = target_size
    if h == th and w == tw:
        return img
    scale = min(tw / w, th / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    if new_w == w and new_h == h:
        return img
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if len(resized.shape) == 2:
        resized = np.expand_dims(resized, axis=-1)
    return resized

def letterbox_image(img, target_size=(512, 640)):
    """
    Resizes and pads the image to match the target_size (H, W).
    img: numpy array of shape (H, W, C)
    target_size: (H, W) -> (512, 640)
    """
    h, w = img.shape[:2]  # Current image height and width
    th, tw = target_size  # Target height (512) and width (640)
    
    # Return immediately if the image is already the exact target size
    if h == th and w == tw:
        return img
        
    resized = resize_to_fit(img, target_size=target_size)
    new_h, new_w = resized.shape[:2]
        
    # Pad to target size (split leftover space evenly on top/bottom and left/right)
    top = (th - new_h) // 2
    bottom = th - new_h - top
    left = (tw - new_w) // 2
    right = tw - new_w - left
    
    # Pad with zeros (black borders) on height and width, leaving channels untouched
    pad_width = ((top, bottom), (left, right), (0, 0))
    padded = np.pad(resized, pad_width, mode='constant', constant_values=0)
    
    return padded  # Return resized and padded image of shape (512, 640, C)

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
        self.data_list = data_list  # List of sample dictionaries (paths and labels)
        self.transform = transform  # Geometric transforms applied to all 4 channels
        self.rgb_transform = rgb_transform  # Lighting/color transforms applied only to RGB
        self.is_train = is_train  # True if training (enables random thermal dropout)
        
    def __len__(self):
        return len(self.data_list)  # Total number of images in the dataset
        
    def __getitem__(self, idx):
        item = self.data_list[idx]  # Get file paths and label for sample 'idx'
        label = item['label']  # 1 = Fire, 0 = No Fire
        
        # 1. Load RGB
        rgb_path = item['rgb_path']
        rgb = cv2.imread(rgb_path)  # Load image from disk (loads in BGR order)
        if rgb is None:
            raise FileNotFoundError(f"Could not read RGB image: {rgb_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB; Shape: (H, W, 3)
        
        # 2. Proportionally downscale RGB to fit inside (512, 640) BEFORE photometric transforms
        # This avoids running fog/glare on multi-megapixel images (~80x faster) while still
        # running BEFORE black letterbox padding so padding borders stay pure black.
        rgb = resize_to_fit(rgb, target_size=(512, 640))
        if self.rgb_transform is not None:
            augmented_rgb = self.rgb_transform(image=rgb)
            rgb = augmented_rgb['image']

        # 3. Pad RGB to exactly 640x512 (W=640, H=512)
        rgb = letterbox_image(rgb, target_size=(512, 640))

        # 4. Load or Create Thermal with Symmetric Modality Dropout
        thermal_path = item.get('thermal_path')
        has_thermal = thermal_path is not None and os.path.exists(thermal_path)
        use_thermal = has_thermal
        drop_rgb_for_thermal = False

        if self.is_train and has_thermal:
            r = random.random()
            if r < 0.25:
                # Thermal Dropout (25%): zero out thermal so model can still detect fire from RGB alone
                use_thermal = False
            elif r < 0.45:
                # RGB Occlusion / Nighttime Dropout (20%): heavily dim RGB when thermal is present
                # Forces the model's 4th channel (Thermal) to detect hidden/smoke-obscured hotspots
                drop_rgb_for_thermal = True

        if use_thermal:
            # FLAME 3 Dataset: Read real thermal temperature map (in degrees Celsius)
            thermal = tifffile.imread(thermal_path)
            # Clip at 500C and normalize to 0.0 - 1.0
            thermal = np.clip(thermal, 0.0, 500.0) / 500.0
            thermal = thermal.astype(np.float32)
        else:
            # Missing thermal or thermal dropout: fill thermal channel with zeros
            thermal = np.zeros(rgb.shape[:2], dtype=np.float32)
            
        # Ensure thermal is 2D, then expand to 3D (H, W, 1) for concatenation
        if len(thermal.shape) == 2:
            thermal = np.expand_dims(thermal, axis=-1)
            
        # Resize and pad thermal image to match the (512, 640) RGB image
        thermal = letterbox_image(thermal, target_size=(512, 640))
            
        # 5. Stack to 4 channels
        # Normalize RGB from 0-255 to 0.0-1.0 as float32 to match Thermal range
        rgb = rgb.astype(np.float32) / 255.0
        if drop_rgb_for_thermal:
            # Simulate dense smoke/nighttime darkness (scale RGB down to 0-10% brightness)
            rgb = rgb * random.uniform(0.0, 0.10)
        
        # Concatenate into [R, G, B, Thermal] along the channel axis
        image_4c = np.concatenate([rgb, thermal], axis=-1) # Shape: (512, 640, 4)
        
        # 6. Apply 4-channel Spatial Augmentations (Albumentations natively supports 4 channels)
        if self.transform is not None:
            augmented = self.transform(image=image_4c)
            image_4c = augmented['image']  # Output shape: (4, 512, 640) tensor
        else:
            # Manually convert (H, W, C) -> (C, H, W) and wrap as a PyTorch tensor
            image_4c = np.transpose(image_4c, (2, 0, 1))
            image_4c = torch.from_numpy(image_4c)
            
        # Return 4-channel tensor and binary label tensor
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
            # Randomly adjusts image brightness and contrast
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.4),
        ])
    return None  # No color augmentations during validation or testing

def get_transforms(is_train=True):
    """
    Returns 4-channel spatial augmentations for train and validation.
    Synchronized across RGB + Thermal.
    """
    if is_train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),  # 50% chance to flip left-right
            A.VerticalFlip(p=0.5),  # 50% chance to flip upside-down
            # Randomly zoom (90%-110%), shift slightly, and rotate (-15 to +15 degrees)
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.0625, 0.0625), rotate=(-15, 15), p=0.5, fill=0),
            ToTensorV2() # Converts HWC to CHW and creates torch Tensor
        ])
    else:
        # For validation/testing, only convert numpy array to PyTorch tensor
        return A.Compose([
            ToTensorV2()
        ])
