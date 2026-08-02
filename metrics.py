import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from utils import tensor_to_numpy

def calculate_psnr(img1, img2):
    """
    img1, img2: torch tensors (C, H, W) in [0, 1]
    """
    img1_np = tensor_to_numpy(img1).squeeze()
    img2_np = tensor_to_numpy(img2).squeeze()
    return psnr(img1_np, img2_np, data_range=255)

def calculate_ssim(img1, img2):
    """
    img1, img2: torch tensors (C, H, W) in [0, 1]
    """
    img1_np = tensor_to_numpy(img1).squeeze()
    img2_np = tensor_to_numpy(img2).squeeze()
    return ssim(img1_np, img2_np, data_range=255)

def calculate_mse(img1, img2):
    """
    img1, img2: torch tensors (C, H, W) in [0, 1]
    """
    img1_np = tensor_to_numpy(img1).astype(np.float32)
    img2_np = tensor_to_numpy(img2).astype(np.float32)
    return np.mean((img1_np - img2_np) ** 2)

class Evaluator:
    def __init__(self):
        pass

    def evaluate(self, sr, hr):
        """
        Batch evaluation.
        """
        psnr_val = 0
        ssim_val = 0
        mse_val = 0
        batch_size = sr.size(0)
        
        for i in range(batch_size):
            psnr_val += calculate_psnr(sr[i], hr[i])
            ssim_val += calculate_ssim(sr[i], hr[i])
            mse_val += calculate_mse(sr[i], hr[i])
            
        return {
            'psnr': psnr_val / batch_size,
            'ssim': ssim_val / batch_size,
            'mse': mse_val / batch_size
        }
