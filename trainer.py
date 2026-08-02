import os
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import pandas as pd
from utils import save_checkpoint, get_timestamp
from metrics import Evaluator

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, config, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        
        self.epochs = config['training']['num_epochs']
        self.grad_clip = config['training']['grad_clip']
        self.use_amp = config['training']['use_amp']
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        
        self.checkpoint_dir = config['logging']['checkpoint_dir']
        self.log_dir = os.path.join(config['logging']['log_dir'], get_timestamp())
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.writer = SummaryWriter(log_dir=self.log_dir) if config['logging']['tensorboard'] else None
        self.evaluator = Evaluator()
        
        self.best_psnr = 0.0
        self.history = []
        self.early_stop_counter = 0
        self.patience = config['training']['early_stopping_patience']

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.epochs} [Train]")
        
        for i, (lr, hr) in enumerate(pbar):
            lr, hr = lr.to(self.device), hr.to(self.device)
            
            self.optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                sr = self.model(lr)
                loss, loss_dict = self.criterion(sr, hr)
            
            self.scaler.scale(loss).backward()
            
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
            if self.writer and i % 10 == 0:
                step = epoch * len(self.train_loader) + i
                for k, v in loss_dict.items():
                    self.writer.add_scalar(f'Loss/{k}', v, step)
                    
        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        total_metrics = {'psnr': 0, 'ssim': 0, 'mse': 0}
        total_loss = 0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{self.epochs} [Val]")
        
        for lr, hr in pbar:
            lr, hr = lr.to(self.device), hr.to(self.device)
            
            sr = self.model(lr)
            loss, _ = self.criterion(sr, hr)
            total_loss += loss.item()
            
            metrics = self.evaluator.evaluate(sr, hr)
            for k, v in metrics.items():
                total_metrics[k] += v
                
        avg_metrics = {k: v / len(self.val_loader) for k, v in total_metrics.items()}
        avg_loss = total_loss / len(self.val_loader)
        
        if self.writer:
            for k, v in avg_metrics.items():
                self.writer.add_scalar(f'Val/{k}', v, epoch)
            self.writer.add_scalar('Val/Loss', avg_loss, epoch)
            
        return avg_loss, avg_metrics

    def fit(self):
        print(f"Starting training on {self.device}...")
        
        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss, val_metrics = self.validate(epoch)
            
            self.scheduler.step()
            
            # Logging history
            epoch_log = {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                **val_metrics
            }
            self.history.append(epoch_log)
            
            # Save CSV log
            if self.config['logging']['csv']:
                pd.DataFrame(self.history).to_csv(os.path.join(self.log_dir, 'history.csv'), index=False)
            
            # Checkpoint
            is_best = val_metrics['psnr'] > self.best_psnr
            if is_best:
                self.best_psnr = val_metrics['psnr']
                self.early_stop_counter = 0
            else:
                self.early_stop_counter += 1
            
            save_checkpoint({
                'epoch': epoch,
                'state_dict': self.model.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict(),
                'best_psnr': self.best_psnr,
                'config': self.config
            }, is_best, self.checkpoint_dir)
            
            print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Val PSNR={val_metrics['psnr']:.2f}")
            
            if self.early_stop_counter >= self.patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break
                
        if self.writer:
            self.writer.close()
        print("Training complete.")
