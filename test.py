import os
import argparse
import time
import torch
import cv2
from torch.utils.data import DataLoader
import numpy as np
from utils import load_config, set_seed, save_image, create_diff_heatmap, tensor_to_numpy
from dataset import SemiconductorDataset, get_transforms
from model import SwinIRRestorer
from metrics import Evaluator

def main(args):
    config = load_config(args.config)
    set_seed(config['seed'])
    device = torch.device(config['device'] if torch.cuda.is_available() else "cpu")
    
    # Dataset
    test_transform = get_transforms('val', config['dataset']['img_size'])
    test_dataset = SemiconductorDataset(
        config['dataset']['test_path'] + "/input",
        config['dataset']['test_path'] + "/target" if os.path.exists(config['dataset']['test_path'] + "/target") else None,
        transform=test_transform
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    # Model
    model = SwinIRRestorer(**config['model']).to(device)
    checkpoint = torch.load(args.weights, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    evaluator = Evaluator()
    results = []
    
    output_dir = os.path.join(config['logging']['result_dir'], 'test_results')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Starting testing on {len(test_dataset)} images...")
    
    start_time = time.time()
    
    with torch.no_grad():
        for i, data in enumerate(test_loader):
            if len(data) == 2 and isinstance(data[1], torch.Tensor):
                lr, hr = data[0].to(device), data[1].to(device)
                has_gt = True
            else:
                lr, filenames = data[0].to(device), data[1]
                has_gt = False
                
            inf_start = time.time()
            sr = model(lr)
            inf_time = time.time() - inf_start
            
            # Save SR image
            filename = f"result_{i}.png" if not has_gt else test_dataset.input_files[i]
            save_image(sr[0], os.path.join(output_dir, filename))
            
            if has_gt:
                metrics = evaluator.evaluate(sr, hr)
                metrics['inf_time'] = inf_time
                results.append(metrics)
                
                # Save comparison
                lr_np = tensor_to_numpy(lr[0])
                sr_np = tensor_to_numpy(sr[0])
                hr_np = tensor_to_numpy(hr[0])
                
                # Resize LR for side-by-side if needed (upscale=2)
                lr_resized = cv2.resize(lr_np, (sr_np.shape[1], sr_np.shape[0]), interpolation=cv2.INTER_NEAREST)
                
                heatmap = create_diff_heatmap(sr_np, hr_np)
                
                # Concatenate: LR | SR | HR | Heatmap
                if len(lr_resized.shape) == 2: lr_resized = cv2.cvtColor(lr_resized, cv2.COLOR_GRAY2BGR)
                if len(sr_np.shape) == 2: sr_np = cv2.cvtColor(sr_np, cv2.COLOR_GRAY2BGR)
                if len(hr_np.shape) == 2: hr_np = cv2.cvtColor(hr_np, cv2.COLOR_GRAY2BGR)
                
                comparison = np.hstack([lr_resized, sr_np, hr_np, heatmap])
                cv2.imwrite(os.path.join(output_dir, f"comp_{filename}"), comparison)

    total_time = time.time() - start_time
    fps = len(test_dataset) / total_time
    
    if results:
        avg_metrics = {k: np.mean([r[k] for r in results]) for k in results[0].keys()}
        print("\nTest Results:")
        for k, v in avg_metrics.items():
            print(f"{k.upper()}: {v:.4f}")
        print(f"Average FPS: {fps:.2f}")
    else:
        print(f"Inference complete. Results saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Semiconductor Restoration Model")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--weights", type=str, default="weights/model_best.pth", help="Path to model weights")
    args = parser.parse_args()
    main(args)
