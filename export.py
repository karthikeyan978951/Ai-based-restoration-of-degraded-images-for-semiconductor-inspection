import argparse
import torch
import os
from model import SwinIRRestorer
from utils import load_config

def export_onnx(model, dummy_input, output_path):
    print(f"Exporting to ONNX: {output_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size', 2: 'height', 3: 'width'},
                      'output': {0: 'batch_size', 2: 'height', 3: 'width'}}
    )
    print("ONNX export complete.")

def export_torchscript(model, dummy_input, output_path):
    print(f"Exporting to TorchScript: {output_path}...")
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(output_path)
    print("TorchScript export complete.")

def main(args):
    config = load_config(args.config)
    device = torch.device("cpu") # Export on CPU for compatibility
    
    model = SwinIRRestorer(**config['model']).to(device)
    if os.path.exists(args.weights):
        checkpoint = torch.load(args.weights, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        print(f"Loaded weights from {args.weights}")
    else:
        print("Warning: No weights found, exporting model with random initialization.")
        
    model.eval()
    
    dummy_input = torch.randn(1, config['dataset']['in_channels'], 
                              config['dataset']['img_size'], 
                              config['dataset']['img_size']).to(device)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.format in ['onnx', 'both']:
        export_onnx(model, dummy_input, os.path.join(args.output_dir, "model.onnx"))
        
    if args.format in ['torchscript', 'both']:
        export_torchscript(model, dummy_input, os.path.join(args.output_dir, "model.pt"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Model to ONNX/TorchScript")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--weights", type=str, default="weights/model_best.pth")
    parser.add_argument("--output_dir", type=str, default="weights/exported")
    parser.add_argument("--format", type=str, choices=['onnx', 'torchscript', 'both'], default='both')
    args = parser.parse_args()
    main(args)
