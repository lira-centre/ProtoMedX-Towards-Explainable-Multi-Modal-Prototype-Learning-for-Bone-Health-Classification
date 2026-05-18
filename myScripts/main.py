#!/usr/bin/env python
"""
Main script for unified deep learning framework
"""
import os
import argparse
import torch
import numpy as np
import random
from pathlib import Path

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
warnings.filterwarnings('ignore', message='computation placer already registered')

from config import ExperimentConfig, get_preset_config
from backbones import create_backbone
from models import create_model
from data_utils import (
    load_diagnosis_data, load_tabular_features, create_data_loaders,
    get_transforms, tscore_to_class
)
from embeddings import extract_and_save_embeddings, load_crossvit_embeddings, load_crossvit_embeddings_fixed, load_crossvit_embeddings_fixed
from train import Trainer

def patch_config(config):
    """Add missing attributes to config objects to ensure compatibility"""
    if hasattr(config, 'training'):
        if not hasattr(config.training, 'early_stopping'):
            config.training.early_stopping = True
        if not hasattr(config.training, 'monitor_metric'):
            config.training.monitor_metric = 'val_accuracy'
        if not hasattr(config.training, 'monitor_mode'):
            config.training.monitor_mode = 'max'
        if not hasattr(config.training, 'patience'):
            config.training.patience = 15
    if hasattr(config, 'data'):
        if not hasattr(config.data, 'val_size'):
            config.data.val_size = 0.2
    return config

def set_seed(seed):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

def main():
    parser = argparse.ArgumentParser(description="Unified Deep Learning Framework")
    
    # Configuration options
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--preset', type=str, 
                       choices=['crossvit_finetune', 'resnet50_frozen', 
                               'vit_tabular', 'efficientnet_b0'],
                       help='Use a preset configuration')
    
    # Override options
    parser.add_argument('--experiment_name', type=str, help='Experiment name')
    parser.add_argument('--mode', type=str, 
                       choices=['vision_only', 'vision_tabular'],
                       help='Training mode')
    parser.add_argument('--task', type=str,
                       choices=['multi_task', 'classification_only', 'regression_only'],
                       help='Task type')
    parser.add_argument('--backbone', type=str, help='Backbone model name')
    parser.add_argument('--freeze_backbone', action='store_true', 
                       help='Freeze backbone weights')
    parser.add_argument('--extract_only', action='store_true',
                       help='Only extract embeddings, don\'t train classifier')
    parser.add_argument('--use_embeddings', action='store_true',
                       help='Train MLP on pre-extracted embeddings')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--lr', type=float, help='Learning rate')
    parser.add_argument('--patience', type=int, help='Early stopping patience')
    parser.add_argument('--no_early_stopping', action='store_true',
                       help='Disable early stopping')
    parser.add_argument('--monitor', type=str, 
                       choices=['val_accuracy', 'val_loss', 'val_rmse'],
                       help='Metric to monitor for early stopping')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config:
        config = ExperimentConfig.load(args.config)
    elif args.preset:
        config = get_preset_config(args.preset)
    else:
        config = ExperimentConfig()
    
    # Patch config to ensure all required attributes exist
    config = patch_config(config)
    
    # Override config with command line arguments
    if args.experiment_name:
        config.experiment_name = args.experiment_name
    if args.mode:
        config.mode = args.mode
    if args.task:
        config.task = args.task
    if args.backbone:
        config.backbone.model_name = args.backbone
    if args.freeze_backbone:
        config.backbone.freeze_backbone = True
    if args.extract_only:
        config.extract_embeddings_only = True
    if args.epochs:
        config.training.epochs = args.epochs
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.lr:
        config.training.learning_rate = args.lr
    if args.patience:
        config.training.patience = args.patience
    if args.no_early_stopping:
        config.training.early_stopping = False
    if args.monitor:
        config.training.monitor_metric = args.monitor
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Set random seed
    set_seed(config.data.random_seed)
    
    # Print configuration
    print("\nConfiguration:")
    print(f"  Experiment: {config.experiment_name}")
    print(f"  Mode: {config.mode}")
    print(f"  Task: {config.task}")
    print(f"  Backbone: {config.backbone.model_name}")
    print(f"  Freeze backbone: {config.backbone.freeze_backbone}")
    print(f"  Batch size: {config.data.batch_size}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Max epochs: {config.training.epochs}")
    print(f"  Early stopping: {config.training.early_stopping}")
    if config.training.early_stopping:
        print(f"  Patience: {config.training.patience}")
        print(f"  Monitor: {config.training.monitor_metric}")
    
    if args.use_embeddings:
        # Train MLP on pre-extracted embeddings
        print("\nTraining MLP on pre-extracted embeddings...")
        train_mlp_from_embeddings(config, device)
    else:
        # Full pipeline with backbone
        print("\nRunning full pipeline...")
        run_full_pipeline(config, device)
    
    print("\nDone!")

def run_full_pipeline(config, device):
    """Run the full training pipeline with backbone"""
    
    # Load data
    print("\nLoading data...")
    train_df, test_df, label_map = load_diagnosis_data(config)
    label_names = sorted(label_map.keys(), key=lambda x: label_map[x])
    
    # Load tabular features if needed
    tabular_features = None
    scaler = None
    if config.mode == "vision_tabular":
        print("Loading tabular features...")
        train_df, test_df, tabular_features, scaler = load_tabular_features(
            config, train_df, test_df
        )
        tabular_dim = len(tabular_features)
        print(f"Using {tabular_dim} tabular features")
    else:
        tabular_dim = None
    
    # Create data loaders
    train_loader, test_loader = create_data_loaders(
        config, train_df, test_df, label_map,
        tabular_features, scaler
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create backbone
    print(f"\nCreating backbone: {config.backbone.model_name}")
    
    # Just extract embeddings if requested
    if config.extract_embeddings_only:
        print("\nExtracting embeddings...")
        # For embedding extraction, we may want to fine-tune first
        backbone = create_backbone(config, for_finetuning=True)
        backbone = backbone.to(device)
        
        # Fine-tune first if not frozen
        if not config.backbone.freeze_backbone:
            print("Fine-tuning backbone first...")
            # Use the backbone directly as it already has a classifier
            trainer = Trainer(backbone, config, device)
            trainer.train(train_loader, test_loader, num_epochs=config.training.epochs)
        
        # Extract embeddings
        extract_and_save_embeddings(
            config, backbone, train_loader, test_loader,
            device, label_names
        )
        return
    
    # For regular training, create backbone without classifier head
    backbone = create_backbone(config, for_finetuning=False)
    
    # Create full model
    print("\nCreating model...")
    model = create_model(config, backbone, tabular_dim=tabular_dim)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = Trainer(model, config, device)
    
    # Train model
    print("\nTraining model...")
    history = trainer.train(train_loader, test_loader)
    
    # Plot training history
    save_path = f"results/{config.experiment_name}_history.png"
    os.makedirs("results", exist_ok=True)
    trainer.plot_history(save_path)
    
    # Final evaluation
    print("\nEvaluating on test set...")
    test_metrics = trainer.evaluate_test(test_loader, label_names)
    
    # Save embeddings if requested
    if config.save_embeddings:
        print("\nExtracting final embeddings...")
        extract_and_save_embeddings(
            config, model.backbone, train_loader, test_loader,
            device, label_names
        )
    
    # Save final config
    config.save(f"results/{config.experiment_name}_config.json")

def train_mlp_from_embeddings(config, device):
    """Train MLP classifier on pre-extracted embeddings"""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from tensorflow import keras
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    import tensorflow as tf
    
    # Load embeddings
    print("\nLoading embeddings...")
    (X_train, y_train), (X_test, y_test), df = load_crossvit_embeddings_fixed(config)
    
    # Debug: Check what columns are available
    print(f"Available columns in embedding data: {list(df.columns)[:10]}...")
    print(f"Does 'AvergeT-Score' exist? {'AvergeT-Score' in df.columns}")
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Create validation split - following original script pattern
    # The original takes validation from the beginning of the training data
    val_size = int(len(X_train) * config.data.val_size)
    X_val = X_train[:val_size]
    y_val = y_train[:val_size]
    X_train = X_train[val_size:]
    y_train = y_train[val_size:]
    
    print(f"Train samples: {len(X_train)}")
    print(f"Val samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Convert to categorical for classification
    y_train_cat = keras.utils.to_categorical(y_train, num_classes=3)
    y_val_cat = keras.utils.to_categorical(y_val, num_classes=3)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes=3)
    
    # Get T-scores if available - following the original script's pattern
    y_train_reg = None
    y_val_reg = None
    y_test_reg = None
    
    if 'AvergeT-Score' in df.columns and config.task in ['multi_task', 'regression_only']:
        # Get T-scores following the original script's data split pattern
        train_mask = df['TrainTestMembership'] == 'Train'
        test_mask = df['TrainTestMembership'] == 'Test'
        
        # Get all training data T-scores first
        all_train_tscores = df[train_mask]['AvergeT-Score'].values.astype('float32')
        
        # Since we already split X_train and X_val, we need to ensure T-scores match
        # The validation split was taken from the beginning of the training data
        y_val_reg = all_train_tscores[:val_size]
        y_train_reg = all_train_tscores[val_size:]
        
        # Get test T-scores
        y_test_reg = df[test_mask]['AvergeT-Score'].values.astype('float32')
        
        print(f"T-score ranges - Train: [{y_train_reg.min():.2f}, {y_train_reg.max():.2f}], "
              f"Val: [{y_val_reg.min():.2f}, {y_val_reg.max():.2f}], "
              f"Test: [{y_test_reg.min():.2f}, {y_test_reg.max():.2f}]")
    else:
        if config.task in ['multi_task', 'regression_only']:
            print("[WARNING] Task requires regression but 'AvergeT-Score' column not found in data.")
    
    # Check if we need to adjust the task based on data availability
    effective_task = config.task
    if config.task in ['multi_task', 'regression_only'] and y_train_reg is None:
        print("[WARNING] Task requires regression but no T-scores found in data. Switching to classification only.")
        effective_task = 'classification_only'
    
    # Build Keras model
    inputs = keras.Input(shape=(X_train.shape[1],), name="embeddings")
    
    x = inputs
    for hidden_dim, dropout in zip(config.mlp.hidden_dims, config.mlp.dropout_rates):
        x = keras.layers.Dense(hidden_dim, activation=config.mlp.activation)(x)
        if dropout > 0:
            x = keras.layers.Dropout(dropout)(x)
    
    # Output heads
    outputs = []
    losses = {}
    loss_weights = {}
    metrics = {}
    
    if effective_task in ['multi_task', 'classification_only']:
        diag_out = keras.layers.Dense(3, activation="softmax", name="diagnosis")(x)
        outputs.append(diag_out)
        losses["diagnosis"] = config.loss.classification_loss
        loss_weights["diagnosis"] = config.loss.alpha if effective_task == 'multi_task' else 1.0
        metrics["diagnosis"] = ["accuracy"]
    
    if effective_task in ['multi_task', 'regression_only'] and y_train_reg is not None:
        tscore_out = keras.layers.Dense(1, name="TScore")(x)
        outputs.append(tscore_out)
        losses["TScore"] = config.loss.regression_loss
        loss_weights["TScore"] = config.loss.beta
    
    # Ensure we have at least one output
    if not outputs:
        print("[ERROR] No outputs defined. Check task configuration and data availability.")
        return
    
    model = keras.Model(inputs, outputs=outputs)
    
    # Compile model - matching original script
    if effective_task == 'multi_task':
        model.compile(
            optimizer=keras.optimizers.Adam(1e-4)  # Fixed: use original learning rate,
            loss=losses,
            loss_weights=loss_weights,
            metrics={"diagnosis": ["accuracy", keras.metrics.Recall(class_id=2, name="recall_osteoporosis")]}
        )
    else:
        model.compile(
            optimizer=keras.optimizers.Adam(1e-4)  # Fixed: use original learning rate,
            loss=losses,
            loss_weights=loss_weights,
            metrics=metrics
        )
    
    # Callbacks - matching original script
    monitor_metric = "val_diagnosis_accuracy" if effective_task in ['multi_task', 'classification_only'] else "val_loss"
    
    early = EarlyStopping(
        monitor=monitor_metric,
        patience=config.training.patience,
        restore_best_weights=True,
        verbose=1
    )
    
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    
    checkpoint = ModelCheckpoint(
        filepath=f"checkpoints/{config.experiment_name}_mlp.keras",
        monitor=monitor_metric,
        mode="max" if "accuracy" in monitor_metric else "min",
        save_best_only=True,
        verbose=1
    )
    
    # Prepare data for training
    if effective_task == 'classification_only':
        train_data = (X_train, y_train_cat)
        val_data = (X_val, y_val_cat)
    elif effective_task == 'regression_only' and y_train_reg is not None:
        train_data = (X_train, y_train_reg)
        val_data = (X_val, y_val_reg)
    elif effective_task == 'multi_task' and y_train_reg is not None:
        train_data = (X_train, {"diagnosis": y_train_cat, "TScore": y_train_reg})
        val_data = (X_val, {"diagnosis": y_val_cat, "TScore": y_val_reg})
    else:
        # Fallback to classification only
        print("[WARNING] Invalid task configuration. Using classification only.")
        effective_task = 'classification_only'
        train_data = (X_train, y_train_cat)
        val_data = (X_val, y_val_cat)
    
    # Train model
    print("\nTraining MLP...")
    history = model.fit(
        *train_data,
        validation_data=val_data,
        epochs=config.training.epochs,
        batch_size=128,
        callbacks=[early, checkpoint],
        verbose=1
    )
    
    # Evaluate
    print("\nEvaluating on test set...")
    if effective_task == 'classification_only':
        test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_acc:.4f}")
        
        # Get predictions for detailed report
        y_pred = model.predict(X_test, verbose=0)
        y_pred_classes = y_pred.argmax(axis=1)
        
        from sklearn.metrics import classification_report, confusion_matrix
        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred_classes,
            target_names=['Normal', 'Osteopenia', 'Osteoporosis'],
            digits=3
        ))
    elif effective_task == 'regression_only' and y_test_reg is not None:
        test_loss = model.evaluate(X_test, y_test_reg, verbose=0)
        print(f"Test Loss: {test_loss:.4f}")
    elif effective_task == 'multi_task' and y_test_reg is not None:
        test_data = {"diagnosis": y_test_cat, "TScore": y_test_reg}
        results = model.evaluate(X_test, test_data, verbose=0)
        
        if isinstance(results, list):
            print(f"Test Loss: {results[0]:.4f}")
            if len(results) > 3:
                # Results format: [total_loss, diagnosis_loss, tscore_loss, diagnosis_accuracy]
                print(f"  Diagnosis Loss: {results[1]:.4f}")
                print(f"  T-Score Loss: {results[2]:.4f}")
                print(f"  Diagnosis Accuracy: {results[3]:.4f}")
        else:
            print(f"Test Loss: {results:.4f}")

if __name__ == "__main__":
    main()