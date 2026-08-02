import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import argparse
from tqdm import tqdm

def add_noise(image, noise_type="gaussian"):
    if noise_type == "gaussian":
        row, col = image.shape
        mean = 0
        var = 0.01
        sigma = var**0.5
        gauss = np.random.normal(mean, sigma, (row, col))
        gauss = gauss.reshape(row, col)
        noisy = image / 255.0 + gauss
        return np.clip(noisy * 255, 0, 255).astype(np.uint8)
    elif noise_type == "speckle":
        row, col = image.shape
        gauss = np.random.randn(row, col)
        gauss = gauss.reshape(row, col)
        noisy = image / 255.0 + (image / 255.0) * gauss * 0.2
        return np.clip(noisy * 255, 0, 255).astype(np.uint8)
    return image

def main(args):
    os.makedirs(os.path.join(args.output_dir, "train/input"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "train/target"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "validation/input"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "validation/target"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "test/input"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "test/target"), exist_ok=True)

    print(f"Generating synthetic semiconductor-like images in {args.output_dir}...")
    
    counts = {"train": args.train_count, "validation": args.val_count, "test": args.test_count}
    
    for split, count in counts.items():
        for i in tqdm(range(count), desc=f"Generating {split}"):
            # Create a base image with some "chip-like" patterns
            # Create a PIL image to draw patterns (use grayscale)
            W = args.size * 2
            pil_target = Image.new('L', (W, W), 0)
            draw = ImageDraw.Draw(pil_target)
            # Draw grid lines
            for j in range(0, W, 20):
                draw.line([(j, 0), (j, W)], fill=200, width=2)
                draw.line([(0, j), (W, j)], fill=200, width=2)
            # Draw defects as filled circles
            for _ in range(10):
                cx = int(np.random.randint(0, W))
                cy = int(np.random.randint(0, W))
                r = int(np.random.randint(2, 8))
                draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=255)

            # Convert to numpy array for subsequent operations
            target = np.array(pil_target, dtype=np.uint8)
            # Create input (degraded)
            # 1. Downsample using PIL for consistent behavior
            pil_input = pil_target.resize((args.size, args.size), resample=Image.Resampling.LANCZOS)
            # 2. Add blur using PIL
            pil_input = pil_input.filter(ImageFilter.GaussianBlur(radius=1.2))
            input_img = np.array(pil_input, dtype=np.uint8)
            # 3. Add noise
            input_img = add_noise(input_img, "gaussian")
            input_img = add_noise(input_img, "speckle")
            
            Image.fromarray(target).save(os.path.join(args.output_dir, f"{split}/target/img_{i}.png"))
            Image.fromarray(input_img).save(os.path.join(args.output_dir, f"{split}/input/img_{i}.png"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Synthetic Data")
    parser.add_argument("--output_dir", type=str, default="dataset")
    parser.add_argument("--size", type=int, default=128, help="Input size (target will be 2x)")
    parser.add_argument("--train_count", type=int, default=100)
    parser.add_argument("--val_count", type=int, default=20)
    parser.add_argument("--test_count", type=int, default=10)
    args = parser.parse_args()
    main(args)
