import argparse
import torch
from torch.utils.data import DataLoader
from utils import load_config, set_seed
from dataset import SemiconductorDataset, get_transforms
from model import SwinIRRestorer
from losses import TotalLoss
from trainer import Trainer

def main(args):
    # Load configuration
    config = load_config(args.config)
    set_seed(config['seed'])
    
    device = torch.device(config['device'] if torch.cuda.is_available() else "cpu")
    
    # Dataset and Dataloaders
    train_transform = get_transforms('train', config['dataset']['img_size'])
    val_transform = get_transforms('val', config['dataset']['img_size'])
    
    train_dataset = SemiconductorDataset(
        config['dataset']['train_path'] + "/input",
        config['dataset']['train_path'] + "/target",
        transform=train_transform
    )
    val_dataset = SemiconductorDataset(
        config['dataset']['val_path'] + "/input",
        config['dataset']['val_path'] + "/target",
        transform=val_transform
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['training']['batch_size'],
        shuffle=True, 
        num_workers=4, 
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['training']['batch_size'],
        shuffle=False, 
        num_workers=4, 
        pin_memory=True
    )
    
    # Model
    model = SwinIRRestorer(**config['model']).to(device)
    
    # Loss, Optimizer, Scheduler
    criterion = TotalLoss(config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    if config['training']['lr_scheduler']['type'] == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=config['training']['lr_scheduler']['T_max'],
            eta_min=config['training']['lr_scheduler']['eta_min']
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
        
    # Resume training if specified
    if config['training']['resume']:
        checkpoint = torch.load(config['training']['resume_path'], map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        print(f"Resumed training from epoch {checkpoint['epoch']}")
        
    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device
    )
    
    # Start Training
    trainer.fit()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Semiconductor Restoration Model")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()
    main(args)
