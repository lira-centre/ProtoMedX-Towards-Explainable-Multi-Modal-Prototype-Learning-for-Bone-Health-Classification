# Unified Deep Learning Framework for Medical Image Classification

A flexible and modular framework for training deep learning models on medical images with optional tabular data integration. This framework unifies and extends the functionality of your original scripts while maintaining compatibility with your existing directory structure.

## Features

- **Multiple Backbone Support**: 50+ models from timm library (ViT, ResNet, EfficientNet, CrossViT, etc.)
- **Flexible Training Modes**: Vision-only or Vision+Tabular multi-modal learning
- **Task Options**: Multi-task learning, classification-only, or regression-only
- **Configurable Architecture**: Customizable MLP layers, activations, dropout
- **Multiple Loss Functions**: CrossEntropy, Focal Loss (for imbalanced data), MSE, MAE, Huber
- **Advanced Training**: Learning rate scheduling, early stopping, best model selection
- **Embedding Extraction**: Extract and save embeddings from any backbone
- **Experiment Management**: Configuration files for reproducibility

## Installation

Ensure you have the required dependencies:

```bash
pip install torch torchvision timm
pip install tensorflow sklearn pandas numpy matplotlib seaborn
pip install Pillow tqdm pyyaml
```

## Quick Start

### 1. Recreate Original Experiments

```bash
# CrossViT fine-tuning (like your original script)
python main.py --preset crossvit_finetune --epochs 50

# Train MLP on pre-extracted CrossViT embeddings
python main.py --use_embeddings --epochs 1000

# CrossViT with tabular data
python main.py --preset crossvit_finetune --mode vision_tabular
```

### 2. Try Different Backbones

```bash
# Vision Transformer
python main.py --backbone vit_base_patch16_224 --epochs 30

# EfficientNet with frozen backbone
python main.py --backbone efficientnet_b0 --freeze_backbone --epochs 20

# ResNet with custom learning rate
python main.py --backbone resnet50 --lr 0.001 --batch_size 16
```

### 3. Extract Embeddings Only

```bash
# Fine-tune and extract embeddings without training classifier
python main.py --backbone densenet121 --extract_only --epochs 25
```

## Configuration System

### Using Presets

```bash
python main.py --preset [crossvit_finetune|resnet50_frozen|vit_tabular|efficientnet_b0]
```

### Custom Configuration Files

Create a configuration file:

```python
from config import ExperimentConfig, BackboneConfig, TrainingConfig

config = ExperimentConfig(
    experiment_name="my_experiment",
    mode="vision_tabular",
    backbone=BackboneConfig(
        model_name="swin_base_patch4_window7_224",
        pretrained=True,
        freeze_backbone=False
    ),
    training=TrainingConfig(
        epochs=100,
        learning_rate=5e-5,
        optimizer="adamw",
        scheduler="cosine",
        scheduler_params={"T_max": 100}
    )
)
config.save("my_config.yaml")
```

Then use it:

```bash
python main.py --config my_config.yaml
```

## Directory Structure

The framework uses your existing directory structure:

```
Files/
├── Inputs/
│   ├── Images/
│   │   └── Processed_Images_Full_Scans/
│   ├── Records/
│   │   ├── Diagnosis.csv
│   │   └── PatientsWithAverageT-Scores.csv
│   └── Embeddings/
│       └── [Generated embedding files]
```

## Supported Backbones

### Vision Transformers
- `vit_base_patch16_224`, `vit_large_patch16_224`
- `deit_base_patch16_224`, `swin_base_patch4_window7_224`

### Convolutional Networks
- `resnet50`, `resnet101`, `resnet152`
- `efficientnet_b0` through `efficientnet_b4`
- `densenet121`, `densenet169`

### Hybrid Models
- `convnext_base`, `convnext_small`, `convnext_tiny`

### CrossViT (Original)
- `crossvit_base_240.in1k`, `crossvit_small_240`

## Advanced Features

### Multi-Task Learning

The framework supports simultaneous classification and regression:

```bash
python main.py --task multi_task --backbone vit_base_patch16_224
```

### Focal Loss for Imbalanced Data

```python
config = ExperimentConfig(
    loss=LossConfig(
        classification_loss="focal_loss",
        focal_gamma=2.0
    )
)
```

### Custom MLP Architecture

```python
config = ExperimentConfig(
    mlp=MLPConfig(
        hidden_dims=[512, 256, 128],
        dropout_rates=[0.5, 0.3, 0.1],
        activation="gelu",
        use_batch_norm=True
    )
)
```

## Output Files

- **Checkpoints**: `checkpoints/{model_name}_best.pth`
- **Embeddings**: `Files/Inputs/Embeddings/{model_name}_[train|test]_embeddings.csv`
- **Results**: `results/{experiment_name}_history.png`
- **Configs**: `results/{experiment_name}_config.json`

## Tips for Best Results

1. **Start with Frozen Backbone**: For small datasets, try `--freeze_backbone` first
2. **Use Appropriate Image Size**: Match the backbone's expected input size
3. **Experiment with Loss Functions**: Try focal loss for imbalanced datasets
4. **Monitor Validation Metrics**: Early stopping prevents overfitting
5. **Save Embeddings**: Useful for offline analysis and ensemble methods

## Extending the Framework

### Add New Loss Functions

Edit `models.py`:

```python
class MyCustomLoss(nn.Module):
    def forward(self, inputs, targets):
        # Your implementation
        return loss
```

### Add New Backbones

Any model from the timm library works automatically:

```bash
python main.py --backbone my_new_model_from_timm
```

## Troubleshooting

- **CUDA Out of Memory**: Reduce batch size with `--batch_size 4`
- **Poor Performance**: Try different learning rates or freeze backbone
- **Slow Training**: Use smaller backbone or reduce image size
- **Class Imbalance**: Use focal loss with `classification_loss="focal_loss"`

## License

This framework is provided as-is for research purposes.