"""
Training utilities and loops
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics._classification import UndefinedMetricWarning
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import warnings
from typing import Dict, Optional, Tuple

def get_optimizer(model, config):
    """Get optimizer based on configuration"""
    if config.training.optimizer == 'adam':
        return optim.Adam(model.parameters(), lr=config.training.learning_rate)
    elif config.training.optimizer == 'adamw':
        return optim.AdamW(model.parameters(), lr=config.training.learning_rate)
    elif config.training.optimizer == 'sgd':
        return optim.SGD(model.parameters(), lr=config.training.learning_rate,
                        momentum=0.9, weight_decay=1e-4)
    else:
        raise ValueError(f"Unknown optimizer: {config.training.optimizer}")

def get_scheduler(optimizer, config):
    """Get learning rate scheduler based on configuration"""
    if config.training.scheduler == 'none':
        return None
    elif config.training.scheduler == 'cosine':
        return CosineAnnealingLR(optimizer, **config.training.scheduler_params)
    elif config.training.scheduler == 'step':
        return StepLR(optimizer, **config.training.scheduler_params)
    elif config.training.scheduler == 'plateau':
        return ReduceLROnPlateau(optimizer, **config.training.scheduler_params)
    else:
        raise ValueError(f"Unknown scheduler: {config.training.scheduler}")

class Trainer:
    """Main trainer class"""
    
    def __init__(self, model, config, device, save_dir="checkpoints"):
        self.model = model
        self.config = config
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Get optimizer and scheduler
        self.optimizer = get_optimizer(model, config)
        self.scheduler = get_scheduler(self.optimizer, config)
        
        # Get loss functions
        self.loss_fns = {}
        self.loss_weights = {}
        
        if config.task in ['multi_task', 'classification_only']:
            if config.loss.classification_loss == 'categorical_crossentropy':
                self.loss_fns['classification'] = nn.CrossEntropyLoss()
            elif config.loss.classification_loss == 'focal_loss':
                from models import FocalLoss
                self.loss_fns['classification'] = FocalLoss(gamma=config.loss.focal_gamma)
            self.loss_weights['classification'] = config.loss.alpha
        
        if config.task in ['multi_task', 'regression_only']:
            if config.loss.regression_loss == 'mse':
                self.loss_fns['regression'] = nn.MSELoss()
            elif config.loss.regression_loss == 'mae':
                self.loss_fns['regression'] = nn.L1Loss()
            elif config.loss.regression_loss == 'huber':
                self.loss_fns['regression'] = nn.HuberLoss()
            self.loss_weights['regression'] = config.loss.beta
        
        # Initialize tracking
        self.best_val_metric = -np.inf
        self.patience_counter = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': {},
            'val_metrics': {}
        }
    
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        all_preds = {'classification': [], 'regression': []}
        all_targets = {'classification': [], 'regression': []}
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch in progress_bar:
            # Initialize targets
            targets_cls = None
            targets_reg = None
            
            # Handle different batch formats
            if isinstance(batch, dict):
                inputs = batch
                if 'classification' in self.loss_fns:
                    targets_cls = batch['label'].to(self.device)
                if 'regression' in self.loss_fns:
                    targets_reg = batch['t_score'].to(self.device)
            else:
                if self.config.mode == "vision_only":
                    images, labels = batch
                    inputs = images.to(self.device)
                    targets_cls = labels.to(self.device)
                else:
                    # Handle other formats
                    inputs = batch
                    targets_cls = batch[-1].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            
            # Calculate losses
            loss = 0
            losses_dict = {}
            
            if 'classification' in outputs and 'classification' in self.loss_fns:
                cls_loss = self.loss_fns['classification'](
                    outputs['classification'], targets_cls
                )
                loss += self.loss_weights['classification'] * cls_loss
                losses_dict['cls'] = cls_loss.item()
                
                # Store predictions
                all_preds['classification'].extend(
                    outputs['classification'].argmax(dim=1).cpu().numpy()
                )
                all_targets['classification'].extend(targets_cls.cpu().numpy())
            
            if 'regression' in outputs and 'regression' in self.loss_fns and targets_reg is not None:
                reg_loss = self.loss_fns['regression'](
                    outputs['regression'].squeeze(), targets_reg
                )
                loss += self.loss_weights['regression'] * reg_loss
                losses_dict['reg'] = reg_loss.item()
                
                # Store predictions
                all_preds['regression'].extend(
                    outputs['regression'].squeeze().cpu().numpy()
                )
                all_targets['regression'].extend(targets_reg.cpu().numpy())
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix(losses_dict)
        
        # Calculate metrics
        metrics = {}
        if all_preds['classification']:
            metrics['accuracy'] = accuracy_score(
                all_targets['classification'], 
                all_preds['classification']
            )
        
        if all_preds['regression']:
            metrics['rmse'] = np.sqrt(mean_squared_error(
                all_targets['regression'],
                all_preds['regression']
            ))
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss, metrics
    
    def validate(self, val_loader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        all_preds = {'classification': [], 'regression': []}
        all_targets = {'classification': [], 'regression': []}
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                # Initialize targets
                targets_cls = None
                targets_reg = None
                
                # Handle different batch formats
                if isinstance(batch, dict):
                    inputs = batch
                    if 'classification' in self.loss_fns:
                        targets_cls = batch['label'].to(self.device)
                    if 'regression' in self.loss_fns:
                        targets_reg = batch['t_score'].to(self.device)
                else:
                    if self.config.mode == "vision_only":
                        images, labels = batch
                        inputs = images.to(self.device)
                        targets_cls = labels.to(self.device)
                    else:
                        inputs = batch
                        targets_cls = batch[-1].to(self.device)
                
                # Forward pass
                outputs = self.model(inputs)
                
                # Calculate losses
                loss = 0
                
                if 'classification' in outputs and 'classification' in self.loss_fns:
                    cls_loss = self.loss_fns['classification'](
                        outputs['classification'], targets_cls
                    )
                    loss += self.loss_weights['classification'] * cls_loss
                    
                    # Store predictions
                    probs = torch.softmax(outputs['classification'], dim=1)
                    all_probs.append(probs.cpu().numpy())
                    all_preds['classification'].extend(
                        outputs['classification'].argmax(dim=1).cpu().numpy()
                    )
                    all_targets['classification'].extend(targets_cls.cpu().numpy())
                
                if 'regression' in outputs and 'regression' in self.loss_fns and targets_reg is not None:
                    reg_loss = self.loss_fns['regression'](
                        outputs['regression'].squeeze(), targets_reg
                    )
                    loss += self.loss_weights['regression'] * reg_loss
                    
                    # Store predictions
                    all_preds['regression'].extend(
                        outputs['regression'].squeeze().cpu().numpy()
                    )
                    all_targets['regression'].extend(targets_reg.cpu().numpy())
                
                total_loss += loss.item()
        
        # Calculate metrics
        metrics = {}
        if all_preds['classification']:
            metrics['accuracy'] = accuracy_score(
                all_targets['classification'],
                all_preds['classification']
            )
            # Add per-class metrics
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UndefinedMetricWarning)
                metrics['classification_report'] = classification_report(
                    all_targets['classification'],
                    all_preds['classification'],
                    output_dict=True,
                    zero_division=0
                )
        
        if all_preds['regression']:
            metrics['rmse'] = np.sqrt(mean_squared_error(
                all_targets['regression'],
                all_preds['regression']
            ))
            metrics['mae'] = mean_absolute_error(
                all_targets['regression'],
                all_preds['regression']
            )
        
        avg_loss = total_loss / len(val_loader)
        
        # Store predictions for later analysis
        self.last_val_preds = all_preds
        self.last_val_targets = all_targets
        if all_probs:
            self.last_val_probs = np.concatenate(all_probs, axis=0)
        
        return avg_loss, metrics
    
    def train(self, train_loader, val_loader, num_epochs=None):
        """Main training loop"""
        if num_epochs is None:
            num_epochs = self.config.training.epochs
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Train
            train_loss, train_metrics = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)
            for k, v in train_metrics.items():
                if k not in self.history['train_metrics']:
                    self.history['train_metrics'][k] = []
                self.history['train_metrics'][k].append(v)
            
            # Validate
            val_loss, val_metrics = self.validate(val_loader)
            self.history['val_loss'].append(val_loss)
            for k, v in val_metrics.items():
                if k not in self.history['val_metrics']:
                    self.history['val_metrics'][k] = []
                if k != 'classification_report':  # Skip detailed report
                    self.history['val_metrics'][k].append(v)
            
            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Print metrics
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            if 'accuracy' in train_metrics:
                print(f"Train Acc: {train_metrics['accuracy']:.4f}, "
                      f"Val Acc: {val_metrics['accuracy']:.4f}")
            if 'rmse' in train_metrics:
                print(f"Train RMSE: {train_metrics['rmse']:.4f}, "
                      f"Val RMSE: {val_metrics['rmse']:.4f}")
            
            # Check for improvement
            if self.config.training.early_stopping:
                # Determine which metric to monitor
                if self.config.training.monitor_metric == "val_accuracy" and 'accuracy' in val_metrics:
                    current_metric = val_metrics['accuracy']
                elif self.config.training.monitor_metric == "val_loss":
                    current_metric = -val_loss  # Negative because we want to minimize
                elif self.config.training.monitor_metric == "val_rmse" and 'rmse' in val_metrics:
                    current_metric = -val_metrics['rmse']  # Negative because we want to minimize
                else:
                    # Default fallback
                    if 'accuracy' in val_metrics:
                        current_metric = val_metrics['accuracy']
                    elif 'rmse' in val_metrics:
                        current_metric = -val_metrics['rmse']
                    else:
                        current_metric = -val_loss
                
                # Check if we should maximize or minimize
                if self.config.training.monitor_mode == "min":
                    current_metric = -current_metric
                
                if current_metric > self.best_val_metric:
                    self.best_val_metric = current_metric
                    self.patience_counter = 0
                    self.save_checkpoint(epoch, val_metrics)
                    print("[SAVED] New best model saved!")
                else:
                    self.patience_counter += 1
                    print(f"No improvement. Patience: {self.patience_counter}/{self.config.training.patience}")
                    if self.patience_counter >= self.config.training.patience:
                        print(f"[EARLY STOPPING] Triggered after {epoch+1} epochs")
                        print(f"Best {self.config.training.monitor_metric}: {self.best_val_metric:.4f}")
                        break
            else:
                # Always save checkpoint if not using early stopping
                self.save_checkpoint(epoch, val_metrics)
        
        # Load best model
        self.load_best_checkpoint()
        
        return self.history
    
    def save_checkpoint(self, epoch, metrics):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'best_val_metric': self.best_val_metric
        }
        
        # Save with descriptive name
        model_name = self.config.backbone.model_name.replace('/', '_')
        checkpoint_path = self.save_dir / f"{model_name}_best.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Also save config
        config_path = self.save_dir / f"{model_name}_config.json"
        self.config.save(str(config_path))
    
    def load_best_checkpoint(self):
        """Load the best checkpoint"""
        model_name = self.config.backbone.model_name.replace('/', '_')
        checkpoint_path = self.save_dir / f"{model_name}_best.pth"
        
        if checkpoint_path.exists():
            # Fix for PyTorch 2.6: explicitly set weights_only=False
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded best checkpoint from epoch {checkpoint['epoch']+1}")
    
    def plot_history(self, save_path=None):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Loss plot
        axes[0, 0].plot(self.history['train_loss'], label='Train')
        axes[0, 0].plot(self.history['val_loss'], label='Validation')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        
        # Accuracy plot
        if 'accuracy' in self.history['train_metrics']:
            axes[0, 1].plot(self.history['train_metrics']['accuracy'], label='Train')
            axes[0, 1].plot(self.history['val_metrics']['accuracy'], label='Validation')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].set_title('Training and Validation Accuracy')
            axes[0, 1].legend()
        
        # RMSE plot
        if 'rmse' in self.history['train_metrics']:
            axes[1, 0].plot(self.history['train_metrics']['rmse'], label='Train')
            axes[1, 0].plot(self.history['val_metrics']['rmse'], label='Validation')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('RMSE')
            axes[1, 0].set_title('Training and Validation RMSE')
            axes[1, 0].legend()
        
        # Confusion matrix
        if hasattr(self, 'last_val_preds') and 'classification' in self.last_val_preds:
            cm = confusion_matrix(
                self.last_val_targets['classification'],
                self.last_val_preds['classification']
            )
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1])
            axes[1, 1].set_xlabel('Predicted')
            axes[1, 1].set_ylabel('True')
            axes[1, 1].set_title('Confusion Matrix')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def evaluate_test(self, test_loader, label_names=None):
        """Final evaluation on test set"""
        test_loss, test_metrics = self.validate(test_loader)
        
        print("\n" + "="*50)
        print("TEST SET RESULTS")
        print("="*50)
        
        print(f"Test Loss: {test_loss:.4f}")
        
        if 'accuracy' in test_metrics:
            print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
            
            # Print detailed classification report
            if label_names is None:
                label_names = ['Normal', 'Osteopenia', 'Osteoporosis']
            
            print("\nClassification Report:")
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UndefinedMetricWarning)
                print(classification_report(
                    self.last_val_targets['classification'],
                    self.last_val_preds['classification'],
                    target_names=label_names,
                    digits=3,
                    zero_division=0
                ))
            
            # Plot confusion matrix
            plt.figure(figsize=(8, 6))
            cm = confusion_matrix(
                self.last_val_targets['classification'],
                self.last_val_preds['classification']
            )
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=label_names, yticklabels=label_names)
            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.title('Test Set Confusion Matrix')
            plt.tight_layout()
            plt.show()
        
        if 'rmse' in test_metrics:
            print(f"Test RMSE: {test_metrics['rmse']:.4f}")
            print(f"Test MAE: {test_metrics['mae']:.4f}")
        
        return test_metrics