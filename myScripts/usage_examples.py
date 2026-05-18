"""
Usage Examples for the Unified Deep Learning Framework

This file contains example commands and configurations for common use cases.
"""

# Basic usage examples as shell commands
EXAMPLES = """
# ============================================================================
# BASIC USAGE EXAMPLES
# ============================================================================

# 1. Fine-tune CrossViT (similar to your original script)
python main.py --preset crossvit_finetune --epochs 50

# 2. Use ResNet50 with frozen backbone (feature extraction only)
python main.py --preset resnet50_frozen --epochs 30

# 3. Vision Transformer with tabular data
python main.py --preset vit_tabular --mode vision_tabular

# 4. Extract embeddings only (no classifier training)
python main.py --backbone efficientnet_b0 --extract_only --epochs 20

# 5. Train MLP on pre-extracted embeddings
python main.py --use_embeddings --epochs 1000

# ============================================================================
# ADVANCED USAGE WITH CUSTOM CONFIGURATIONS
# ============================================================================

# 6. Custom backbone with specific settings
python main.py --backbone densenet121 --lr 0.0001 --batch_size 16 --epochs 40

# 7. Classification only task
python main.py --backbone resnet50 --task classification_only --freeze_backbone

# 8. Multi-task learning with custom loss weights
# First create a config file, then use it
python create_custom_config.py --alpha 0.7 --beta 0.3
python main.py --config custom_config.yaml

# ============================================================================
# BACKBONE OPTIONS (from timm library)
# ============================================================================
# Vision Transformers: vit_base_patch16_224, vit_large_patch16_224, deit_base_patch16_224
# Swin Transformers: swin_base_patch4_window7_224, swin_small_patch4_window7_224
# ConvNets: resnet50, resnet101, efficientnet_b0-b4, densenet121
# Hybrid: convnext_base, convnext_tiny
# CrossViT: crossvit_base_240.in1k, crossvit_small_240

"""

# Example Python script for creating custom configurations
CREATE_CONFIG_SCRIPT = '''
#!/usr/bin/env python
"""
Create custom configuration files
"""
from config import ExperimentConfig, BackboneConfig, TrainingConfig, MLPConfig, LossConfig

# Example 1: High learning rate with cosine annealing
config1 = ExperimentConfig(
    experiment_name="high_lr_cosine",
    mode="vision_only",
    backbone=BackboneConfig(
        model_name="efficientnet_b2",
        pretrained=True,
        freeze_backbone=False
    ),
    training=TrainingConfig(
        learning_rate=1e-3,
        epochs=100,
        optimizer="adamw",
        scheduler="cosine",
        scheduler_params={"T_max": 100}
    )
)
config1.save("high_lr_cosine.yaml")

# Example 2: Focal loss for imbalanced data
config2 = ExperimentConfig(
    experiment_name="focal_loss_experiment",
    loss=LossConfig(
        classification_loss="focal_loss",
        focal_gamma=2.0,
        alpha=0.8,
        beta=0.2
    )
)
config2.save("focal_loss.yaml")

# Example 3: Deep MLP with batch norm
config3 = ExperimentConfig(
    experiment_name="deep_mlp",
    mlp=MLPConfig(
        hidden_dims=[512, 256, 128, 64],
        dropout_rates=[0.5, 0.4, 0.3, 0.2],
        activation="gelu",
        use_batch_norm=True
    )
)
config3.save("deep_mlp.yaml")
'''

# Example for batch processing multiple experiments
BATCH_EXPERIMENTS_SCRIPT = '''
#!/usr/bin/env python
"""
Run multiple experiments in sequence
"""
import subprocess
import itertools

# Define experiment grid
backbones = ["resnet50", "efficientnet_b0", "vit_base_patch16_224"]
learning_rates = [1e-4, 5e-4, 1e-3]
freeze_options = [True, False]

# Run all combinations
for backbone, lr, freeze in itertools.product(backbones, learning_rates, freeze_options):
    exp_name = f"{backbone}_lr{lr}_freeze{freeze}"
    cmd = [
        "python", "main.py",
        "--backbone", backbone,
        "--lr", str(lr),
        "--experiment_name", exp_name,
        "--epochs", "30"
    ]
    if freeze:
        cmd.append("--freeze_backbone")
    
    print(f"Running: {exp_name}")
    subprocess.run(cmd)
'''

# Programmatic usage example
PROGRAMMATIC_USAGE = '''
#!/usr/bin/env python
"""
Example of using the framework programmatically
"""
import torch
from config import ExperimentConfig, get_preset_config
from backbones import create_backbone
from models import create_model
from data_utils import load_diagnosis_data, create_data_loaders
from train import Trainer

# Load configuration
config = get_preset_config("efficientnet_b0")
config.training.epochs = 50
config.experiment_name = "my_experiment"

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load data
train_df, test_df, label_map = load_diagnosis_data(config)
train_loader, test_loader = create_data_loaders(
    config, train_df, test_df, label_map
)

# Create model
backbone = create_backbone(config, for_finetuning=True)
model = create_model(config, backbone)
model = model.to(device)

# Train
trainer = Trainer(model, config, device)
history = trainer.train(train_loader, test_loader)

# Evaluate
test_metrics = trainer.evaluate_test(test_loader)
print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
'''

# Feature comparison with original scripts
FEATURE_COMPARISON = """
# ============================================================================
# FEATURE COMPARISON WITH ORIGINAL SCRIPTS
# ============================================================================

ORIGINAL SCRIPTS:
- Fixed to CrossViT backbone
- Hardcoded directories and parameters
- Separate scripts for vision-only and vision+tabular
- Fixed loss functions and architectures

NEW UNIFIED FRAMEWORK:
- Any timm backbone model (50+ options)
- Configurable everything via config files or CLI
- Single unified pipeline for all modes
- Multiple loss functions (CrossEntropy, Focal, MSE, MAE, Huber)
- Flexible MLP architectures
- Learning rate scheduling
- Automatic experiment tracking
- Embedding extraction for any model
- Both PyTorch and TensorFlow/Keras support

# ============================================================================
# DIRECTORY STRUCTURE (unchanged from original)
# ============================================================================
Files/
├── Inputs/
│   ├── Images/
│   │   └── Processed_Images_Full_Scans/
│   ├── Records/
│   │   ├── Diagnosis.csv
│   │   └── PatientsWithAverageT-Scores.csv
│   └── Embeddings/
│       └── [Generated embedding files]
└── Outputs/
    └── [Model checkpoints and results]

# ============================================================================
# KEY ADVANTAGES
# ============================================================================

1. FLEXIBILITY:
   - Change backbone with one parameter
   - Mix and match components
   - Easy experimentation

2. REPRODUCIBILITY:
   - Save and load exact configurations
   - Consistent results across runs

3. EFFICIENCY:
   - Reuse code across experiments
   - Batch processing capabilities
   - Automatic best model selection

4. EXTENSIBILITY:
   - Easy to add new backbones
   - Simple to implement new loss functions
   - Modular design for customization
"""

if __name__ == "__main__":
    print(EXAMPLES)
    print("\nFor more advanced usage, see the example scripts in this file.")
    print("\nTo recreate your original experiments:")
    print("1. CrossViT fine-tuning: python main.py --preset crossvit_finetune")
    print("2. MLP on embeddings: python main.py --use_embeddings")
    print("3. With tabular data: python main.py --preset vit_tabular --mode vision_tabular")
