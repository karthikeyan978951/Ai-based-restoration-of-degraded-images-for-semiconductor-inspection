import os
import argparse
import torch
import cv2
import numpy as np
from utils import load_config, save_image, denormalize
from model import SwinIRRestorer
import albumentations as A
from albumentations.pytorch import TO_TENSOR_V2

def get_inference_transform():
    return A.Compose([
        A.Normalize(mean=(0.5,), std=(0.5,)),
        TO_TENSOR_V2(),
    ])

def process_image(model, img_path, device, transform):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not read image {img_path}")
        return None
    
    h, w = img.shape
    # Ensure dimensions are multiples of window size (8)
    new_h = (h // 8) * 8
    new_w = (w // 8) * 8
    if new_h != h or new_w != w:
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
    img_input = np.expand_dims(img, axis=-1)
    img_tensor = transform(image=img_input)['image'].unsqueeze(0).to(device)
    
    with torch.no_grad():
        sr = model(img_tensor)
        
    return sr[0]

def main(args):
    config = load_config(args.config)
    device = torch.device(config['device'] if torch.cuda.is_available() else "cpu")
    
    # Model
    model = SwinIRRestorer(**config['model']).to(device)
    checkpoint = torch.load(args.weights, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    transform = get_inference_transform()
    
    os.makedirs(args.output, exist_ok=True)
    
    if os.path.isfile(args.input):
        inputs = [args.input]
    else:
        inputs = [os.path.join(args.input, f) for f in os.listdir(args.input) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]
        
    print(f"Processing {len(inputs)} images...")
    
    for img_path in inputs:
        filename = os.path.basename(img_path)
        sr_tensor = process_image(model, img_path, device, transform)
        
        if sr_tensor is not None:
            save_path = os.path.join(args.output, f"restored_{filename}")
            save_image(sr_tensor, save_path)
            print(f"Saved: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference for Semiconductor Restoration")
    parser.add_argument("--input", type=str, required=True, help="Path to input image or folder")
    parser.add_argument("--output", type=str, default="outputs/inference", help="Path to output folder")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--weights", type=str, default="weights/model_best.pth", help="Path to model weights")
    args = parser.parse_args()
    main(args)
