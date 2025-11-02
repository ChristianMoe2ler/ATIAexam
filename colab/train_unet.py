import os
import sys
import argparse
import time
import numpy as np
from pathlib import Path

import torch as th
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    print("Warning: TensorBoard not available. Install with: pip install tensorboard")
    SummaryWriter = None
    TENSORBOARD_AVAILABLE = False

# Add project root to path
sys.path.append("..")
sys.path.append(".")

from content.drive.MyDrive.ATIA.guided_diffusion.segmentation_unet import SegmentationUNet #type: ignore
from content.drive.MyDrive.ATIA.guided_diffusion.LungLoader import MyImageDataset #type: ignore
from content.drive.MyDrive.ATIA.guided_diffusion import logger #type: ignore


def dice_coefficient(pred, target, smooth=1e-6):
    """
    Calculate Dice coefficient for binary segmentation.
    
    Args:
        pred: Predicted probabilities [N, 1, H, W]
        target: Ground truth masks [N, 1, H, W]
        smooth: Smoothing factor to avoid division by zero
    
    Returns:
        Dice coefficient as scalar tensor
    """
    pred = th.sigmoid(pred)
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2 * intersection + smooth) / (union + smooth)
    return dice.mean()


def dice_loss(pred, target, smooth=1e-6):
    """Dice loss = 1 - Dice coefficient"""
    return 1 - dice_coefficient(pred, target, smooth)


def combined_loss(pred, target, bce_weight=1.0, dice_weight=1.0):
    """
    Combined BCE + Dice loss for segmentation.
    
    Args:
        pred: Raw logits [N, 1, H, W]
        target: Binary masks [N, 1, H, W]
        bce_weight: Weight for BCE loss
        dice_weight: Weight for Dice loss
    
    Returns:
        Combined loss
    """
    bce = F.binary_cross_entropy_with_logits(pred, target)
    dice = dice_loss(pred, target)
    return bce_weight * bce + dice_weight * dice


def iou_score(pred, target, threshold=0.5, smooth=1e-6):
    """
    Calculate Intersection over Union (IoU) score.
    """
    pred = (th.sigmoid(pred) > threshold).float()
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou.mean()


class SegmentationTrainer:
    """
    Training class for SegmentationUNet.
    """
    
    def __init__(self, args):
        self.args = args
        self.device = th.device('cuda' if th.cuda.is_available() and not args.use_cpu else 'cpu')
        
        # Create directories
        os.makedirs(args.log_dir, exist_ok=True)
        os.makedirs(args.save_dir, exist_ok=True)
        
        # Setup logger and tensorboard
        logger.configure(dir=args.log_dir, format_strs=['stdout', 'log', 'csv'])
        
        if TENSORBOARD_AVAILABLE:
            self.writer = SummaryWriter(log_dir=os.path.join(args.log_dir, 'tensorboard'))
        else:
            self.writer = None
        
        # Create model
        self.model = self._create_model()
        self.model.to(self.device)
        
        # Create optimizer and scheduler
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=args.lr, 
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999)
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='max',  # Maximize validation Dice
            factor=0.5, 
            patience=args.lr_patience,
            min_lr=1e-7
        )
        
        # Create data loaders
        self.train_loader, self.val_loader = self._create_data_loaders()
        
        # Training state
        self.epoch = 0
        self.step = 0
        self.best_val_dice = 0.0
        
        # Resume from checkpoint if specified
        if args.resume_checkpoint:
            self._load_checkpoint(args.resume_checkpoint)
        
        logger.log(f"Training setup complete. Using device: {self.device}")
        logger.log(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.log(f"Training samples: {len(self.train_loader.dataset)}")
        logger.log(f"Validation samples: {len(self.val_loader.dataset)}")
    
    def _create_model(self):
        """Create the SegmentationUNet model."""
        model = SegmentationUNet(
            image_size=self.args.image_size,
            in_channels=self.args.in_channels,
            model_channels=self.args.model_channels,
            out_channels=1,  # Binary segmentation
            num_res_blocks=self.args.num_res_blocks,
            attention_resolutions=self.args.attention_resolutions,
            dropout=self.args.dropout,
            channel_mult=self.args.channel_mult,
            conv_resample=True,
            dims=2,
            use_checkpoint=self.args.use_checkpoint,
            use_fp16=self.args.use_fp16,
            num_heads=self.args.num_heads,
            num_head_channels=self.args.num_head_channels,
            use_new_attention_order=self.args.use_new_attention_order,
        )
        
        # Apply torch.compile for speedup if available
        if self.args.use_compile and hasattr(th, 'compile'):
            logger.log("Compiling model with torch.compile...")
            try:
                model = th.compile(model, mode='reduce-overhead')
                logger.log("Model successfully compiled!")
            except Exception as e:
                logger.log(f"torch.compile failed: {e}")
                logger.log("Continuing without compilation...")
        
        return model
    
    def _create_data_loaders(self):
        """Create train and validation data loaders."""
        
        # Training dataset with augmentation
        train_dataset = MyImageDataset(
            path=self.args.data_dir,
            data_split="train",
            is_text_file=True,
            augmentation=True
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=self.args.num_workers,
            pin_memory=True,
            drop_last=True
        )
        
        # Validation dataset without augmentation
        val_dataset = MyImageDataset(
            path=self.args.data_dir,
            data_split="val",
            is_text_file=True,
            augmentation=False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    def _save_checkpoint(self, filename):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'step': self.step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_dice': self.best_val_dice,
            'args': self.args,
        }
        
        filepath = os.path.join(self.args.save_dir, filename)
        th.save(checkpoint, filepath)
        logger.log(f"Checkpoint saved: {filepath}")
    
    def _load_checkpoint(self, checkpoint_path):
        """Load training checkpoint."""
        logger.log(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = th.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.step = checkpoint['step']
        self.best_val_dice = checkpoint['best_val_dice']
        
        logger.log(f"Resumed from epoch {self.epoch}, step {self.step}")
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0.0
        epoch_dice = 0.0
        epoch_iou = 0.0
        num_batches = 0
        
        for batch_idx, (images, masks) in enumerate(self.train_loader):
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Calculate loss
            loss = combined_loss(
                outputs, masks, 
                bce_weight=self.args.bce_weight,
                dice_weight=self.args.dice_weight
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.args.grad_clip > 0:
                th.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
            
            self.optimizer.step()
            
            # Calculate metrics
            with th.no_grad():
                dice = dice_coefficient(outputs, masks)
                iou = iou_score(outputs, masks)
            
            # Update running averages
            epoch_loss += loss.item()
            epoch_dice += dice.item()
            epoch_iou += iou.item()
            num_batches += 1
            
            # Log batch statistics
            if batch_idx % self.args.log_interval == 0:
                logger.log(
                    f"Epoch {self.epoch}, Batch {batch_idx}/{len(self.train_loader)}, "
                    f"Loss: {loss.item():.4f}, Dice: {dice.item():.4f}, IoU: {iou.item():.4f}"
                )
                
                # Tensorboard logging
                if self.writer:
                    self.writer.add_scalar('train/batch_loss', loss.item(), self.step)
                    self.writer.add_scalar('train/batch_dice', dice.item(), self.step)
                    self.writer.add_scalar('train/batch_iou', iou.item(), self.step)
                    self.writer.add_scalar('train/learning_rate', self.optimizer.param_groups[0]['lr'], self.step)
            
            self.step += 1
        
        # Calculate epoch averages
        avg_loss = epoch_loss / num_batches
        avg_dice = epoch_dice / num_batches
        avg_iou = epoch_iou / num_batches
        
        return avg_loss, avg_dice, avg_iou
    
    def validate(self):
        """Validate the model."""
        self.model.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_iou = 0.0
        num_batches = 0
        
        with th.no_grad():
            for images, masks in self.val_loader:
                images = images.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True)
                
                outputs = self.model(images)
                loss = combined_loss(
                    outputs, masks,
                    bce_weight=self.args.bce_weight,
                    dice_weight=self.args.dice_weight
                )
                
                dice = dice_coefficient(outputs, masks)
                iou = iou_score(outputs, masks)
                
                val_loss += loss.item()
                val_dice += dice.item()
                val_iou += iou.item()
                num_batches += 1
        
        # Calculate averages
        avg_loss = val_loss / num_batches
        avg_dice = val_dice / num_batches
        avg_iou = val_iou / num_batches
        
        return avg_loss, avg_dice, avg_iou
    
    def train(self):
        """Main training loop."""
        logger.log(f"Starting training for {self.args.num_epochs} epochs...")
        
        for epoch in range(self.epoch, self.args.num_epochs):
            self.epoch = epoch
            start_time = time.time()
            
            # Train
            train_loss, train_dice, train_iou = self.train_epoch()
            
            # Validate
            val_loss, val_dice, val_iou = self.validate()
            
            # Update learning rate scheduler
            self.scheduler.step(val_dice)
            
            epoch_time = time.time() - start_time
            
            # Log epoch results
            logger.log(
                f"Epoch {epoch+1}/{self.args.num_epochs} ({epoch_time:.1f}s) - "
                f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}, Train IoU: {train_iou:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}, Val IoU: {val_iou:.4f}"
            )
            
            # Tensorboard logging
            if self.writer:
                self.writer.add_scalar('epoch/train_loss', train_loss, epoch)
                self.writer.add_scalar('epoch/train_dice', train_dice, epoch)
                self.writer.add_scalar('epoch/train_iou', train_iou, epoch)
                self.writer.add_scalar('epoch/val_loss', val_loss, epoch)
                self.writer.add_scalar('epoch/val_dice', val_dice, epoch)
                self.writer.add_scalar('epoch/val_iou', val_iou, epoch)
            
            # Save checkpoints
            if (epoch + 1) % self.args.save_interval == 0:
                self._save_checkpoint(f'checkpoint_epoch_{epoch+1}.pt')
            
            # Save best model
            if val_dice > self.best_val_dice:
                self.best_val_dice = val_dice
                self._save_checkpoint('best_model.pt')
                logger.log(f"New best validation Dice: {val_dice:.4f}")
            
            # Save latest model
            self._save_checkpoint('latest_model.pt')
        
        logger.log("Training completed!")
        if self.writer:
            self.writer.close()


def create_argparser():
    """Create argument parser with all training options."""
    parser = argparse.ArgumentParser(description='Train SegmentationUNet')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='/content/combined/combined',
                       help='Path to dataset directory')
    parser.add_argument('--image_size', type=int, default=128,
                       help='Input image size')
    parser.add_argument('--in_channels', type=int, default=1,
                       help='Number of input channels (1 for grayscale, 3 for RGB)')
    
    # Model arguments
    parser.add_argument('--model_channels', type=int, default=64,
                       help='Base channel count for the model')
    parser.add_argument('--num_res_blocks', type=int, default=1,
                       help='Number of residual blocks per downsample')
    parser.add_argument('--attention_resolutions', type=int, nargs='+', default=[8, 16],
                       help='Resolutions at which to apply attention')
    parser.add_argument('--channel_mult', type=int, nargs='+', default=[1, 1, 2, 3, 4],
                       help='Channel multiplier for each level')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout probability')
    parser.add_argument('--num_heads', type=int, default=4,
                       help='Number of attention heads')
    parser.add_argument('--num_head_channels', type=int, default=-1,
                       help='Number of channels per attention head')
    parser.add_argument('--use_new_attention_order', action='store_true',
                       help='Use new attention order')
    parser.add_argument('--use_checkpoint', action='store_true',
                       help='Use gradient checkpointing')
    parser.add_argument('--use_fp16', action='store_true',
                       help='Use mixed precision training')
    parser.add_argument('--use_compile', action='store_true',
                       help='Use torch.compile for speedup')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay')
    parser.add_argument('--lr_patience', type=int, default=10,
                       help='Patience for learning rate scheduler')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                       help='Gradient clipping threshold')
    
    # Loss arguments
    parser.add_argument('--bce_weight', type=float, default=1.0,
                       help='Weight for BCE loss')
    parser.add_argument('--dice_weight', type=float, default=1.0,
                       help='Weight for Dice loss')
    
    # Logging and saving
    parser.add_argument('--log_dir', type=str, default='logs',
                       help='Directory for logs')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory for model checkpoints')
    parser.add_argument('--log_interval', type=int, default=10,
                       help='Logging interval in batches')
    parser.add_argument('--save_interval', type=int, default=4,
                       help='Checkpoint saving interval in epochs')
    parser.add_argument('--resume_checkpoint', type=str, default='',
                       help='Path to checkpoint to resume from')
    
    # System arguments
    parser.add_argument('--num_workers', type=int, default=8,
                       help='Number of data loader workers')
    parser.add_argument('--use_cpu', action='store_true',
                       help='Force CPU usage')
    
    return parser


if __name__ == "__main__":
    parser = create_argparser()
    args = parser.parse_args()
    
    # Create trainer and start training
    trainer = SegmentationTrainer(args)
    trainer.train()