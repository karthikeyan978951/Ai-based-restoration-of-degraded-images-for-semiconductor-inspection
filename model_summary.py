import argparse
import torch
from model import SwinIRRestorer
from utils import load_config

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def main(args):
    config = load_config(args.config)
    model = SwinIRRestorer(**config['model'])
    
    print("="*50)
    print("Model Summary")
    print("="*50)
    print(f"Model Name: SwinIRRestorer (Enhanced)")
    print(f"Input Channels: {config['model']['in_chans']}")
    print(f"Upscale Factor: {config['model']['upscale']}")
    print(f"Embed Dimension: {config['model']['embed_dim']}")
    print(f"Number of Transformer Blocks: {sum(config['model']['depths'])}")
    print(f"Total Trainable Parameters: {count_parameters(model):,}")
    print("="*50)
    
    if args.verbose:
        print(model)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show Model Summary")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    main(args)
