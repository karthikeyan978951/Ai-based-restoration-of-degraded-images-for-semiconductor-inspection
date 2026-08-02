import os
import cv2
import numpy as np
# Compatibility shim: some OpenCV wheels (notably newer headless builds) may
# omit the legacy CV_... constants that albumentations expects. Provide
# fallbacks so imports don't fail.
_cv_fallbacks = {
    'CV_8U': 0,
    'CV_8S': 1,
    'CV_16U': 2,
    'CV_16S': 3,
    'CV_32S': 4,
    'CV_32F': 5,
    'CV_64F': 6,
}

for _name, _val in _cv_fallbacks.items():
    if not hasattr(cv2, _name):
        try:
            _ = getattr(cv2, _name)
        except Exception:
            setattr(cv2, _name, _val)

# Interpolation and border constants sometimes moved/omitted; provide safe defaults
_interp_fallbacks = {
    'INTER_NEAREST': 0,
    'INTER_LINEAR': 1,
    'INTER_CUBIC': 2,
    'INTER_AREA': 3,
    'INTER_LANCZOS4': 4,
    'BORDER_CONSTANT': 0,
    'BORDER_REFLECT': 1,
    'BORDER_REFLECT_101': 2,
}
for _name, _val in _interp_fallbacks.items():
    if not hasattr(cv2, _name):
        try:
            _ = getattr(cv2, _name)
        except Exception:
            setattr(cv2, _name, _val)
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

class SemiconductorDataset(Dataset):
    """
    Dataset class for semiconductor inspection image restoration.
    Supports grayscale images, paired input-target for training/val,
    and single input for testing.
    """
    def __init__(self, input_dir, target_dir=None, transform=None, cache=False):
        self.input_dir = input_dir
        self.target_dir = target_dir
        self.transform = transform
        self.cache = cache
        
        self.input_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))])
        
        if self.cache:
            self.cached_inputs = []
            self.cached_targets = []
            print(f"Caching dataset from {input_dir}...")
            for f in self.input_files:
                img = cv2.imread(os.path.join(input_dir, f), cv2.IMREAD_GRAYSCALE)
                self.cached_inputs.append(img)
                if self.target_dir:
                    target = cv2.imread(os.path.join(target_dir, f), cv2.IMREAD_GRAYSCALE)
                    self.cached_targets.append(target)

    def __len__(self):
        return len(self.input_files)

    def __getitem__(self, idx):
        if self.cache:
            img_input = self.cached_inputs[idx]
            img_target = self.cached_targets[idx] if self.target_dir else None
        else:
            filename = self.input_files[idx]
            img_input = cv2.imread(os.path.join(self.input_dir, filename), cv2.IMREAD_GRAYSCALE)
            img_target = None
            if self.target_dir:
                img_target = cv2.imread(os.path.join(self.target_dir, filename), cv2.IMREAD_GRAYSCALE)

        if img_input is None:
            raise ValueError(f"Could not read image: {self.input_files[idx]}")

        # Ensure 3D (H, W, 1) for albumentations
        img_input = np.expand_dims(img_input, axis=-1)
        if img_target is not None:
            img_target = np.expand_dims(img_target, axis=-1)
            
            if self.transform:
                augmented = self.transform(image=img_input, mask=img_target)
                img_input = augmented['image']
                img_target = augmented['mask']
            else:
                img_input = torch.from_numpy(img_input).permute(2, 0, 1).float() / 255.0
                img_target = torch.from_numpy(img_target).permute(2, 0, 1).float() / 255.0
                
            return img_input, img_target
        else:
            if self.transform:
                augmented = self.transform(image=img_input)
                img_input = augmented['image']
            else:
                img_input = torch.from_numpy(img_input).permute(2, 0, 1).float() / 255.0
                
            return img_input, self.input_files[idx]

def get_transforms(mode='train', img_size=256):
    """
    Returns albumentations transforms for training, validation, or testing.
    """
    if mode == 'train':
        return A.Compose([
            A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.5, 1.0), p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
                A.MultiplicativeNoise(multiplier=(0.9, 1.1), elementwise=True, p=0.5), # Speckle-like
            ], p=0.3),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 7), p=0.5),
                A.MotionBlur(blur_limit=(3, 7), p=0.5),
            ], p=0.3),
            A.Normalize(mean=(0.5,), std=(0.5,)),
            ToTensorV2(),
        ], additional_targets={'mask': 'image'})
    
    elif mode == 'val':
        return A.Compose([
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=(0.5,), std=(0.5,)),
            ToTensorV2(),
        ], additional_targets={'mask': 'image'})
    
    else: # test / inference
        return A.Compose([
            A.Normalize(mean=(0.5,), std=(0.5,)),
            ToTensorV2(),
        ])
