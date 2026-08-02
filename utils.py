import os
import torch
import random
import numpy as np
import cv2
from datetime import datetime
import yaml

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def save_checkpoint(state, is_best, checkpoint_dir, filename='checkpoint.pth'):
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, filename)
    torch.save(state, path)
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'model_best.pth')
        torch.save(state, best_path)

def denormalize(tensor, mean=(0.5,), std=(0.5,)):
    """
    Denormalize a tensor image with mean and standard deviation.
    """
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor

def tensor_to_numpy(tensor):
    """
    Convert a torch tensor (C, H, W) to a numpy array (H, W, C) in [0, 255].
    """
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return img

def save_image(tensor, path):
    """
    Save a single image tensor to disk.
    """
    img = tensor_to_numpy(tensor)
    if img.shape[2] == 1:
        img = img.squeeze(2)
    cv2.imwrite(path, img)

def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def create_diff_heatmap(img1, img2):
    """
    Create a heatmap showing the absolute difference between two images.
    """
    diff = cv2.absdiff(img1, img2)
    heatmap = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
    return heatmap
