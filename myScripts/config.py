"""
Configuration management for the unified framework
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import yaml
import json

@dataclass
class DataConfig:
    """Data-related configuration"""
    image_dir: str = "../../Files/Inputs/Images/Processed_Images_Full_Scans"
    csv_path: str = "../../Files/Inputs/Records/Diagnosis.csv"
    label_csv: str = "../../../Files/Inputs/Records/PatientsWithAverageT-Scores.csv"
    embedding_folder: str = "../../../Files/Inputs/Embeddings"
    test_size: float = 0.2
    val_size: float = 0.2
    batch_size: int = 8
    image_size: int = 240
    random_seed: int = 42
    
@dataclass
class BackboneConfig:
    """Backbone model configuration"""
    model_name: str = "crossvit_base_240.in1k"  # timm model name
    pretrained: bool = True
    freeze_backbone: bool = False
    num_classes: int = 3  # for fine-tuning
    dropout_rate: float = 0.0
    
@dataclass
class TrainingConfig:
    """Training configuration"""
    epochs: int = 50
    learning_rate: float = 1e-4
    patience: int = 5
    optimizer: str = "adam"  # adam, sgd, adamw
    scheduler: str = "none"  # none, cosine, step, plateau
    scheduler_params: Dict[str, Any] = field(default_factory=dict)
    
@dataclass
class MLPConfig:
    """MLP classifier configuration"""
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    dropout_rates: List[float] = field(default_factory=lambda: [0.3, 0.0])
    activation: str = "relu"  # relu, gelu, silu
    use_batch_norm: bool = False
    
@dataclass
class LossConfig:
    """Loss function configuration"""
    classification_loss: str = "categorical_crossentropy"  # categorical_crossentropy, focal_loss
    regression_loss: str = "mse"  # mse, mae, huber
    alpha: float = 0.6  # weight for classification loss
    beta: float = 0.4   # weight for regression loss
    focal_gamma: float = 2.0  # for focal loss
    
@dataclass
class ExperimentConfig:
    """Main experiment configuration"""
    experiment_name: str = "unified_framework"
    mode: str = "vision_only"  # vision_only, vision_tabular
    task: str = "multi_task"  # multi_task, classification_only, regression_only
    extract_embeddings_only: bool = False
    save_embeddings: bool = True
    
    # Sub-configurations
    data: DataConfig = field(default_factory=DataConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    mlp: MLPConfig = field(default_factory=MLPConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    
    def save(self, path: str):
        """Save configuration to file"""
        config_dict = self.__dict__.copy()
        # Convert dataclasses to dicts
        for key, value in config_dict.items():
            if hasattr(value, '__dict__'):
                config_dict[key] = value.__dict__
        
        if path.endswith('.yaml') or path.endswith('.yml'):
            with open(path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        else:
            with open(path, 'w') as f:
                json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load(cls, path: str):
        """Load configuration from file"""
        if path.endswith('.yaml') or path.endswith('.yml'):
            with open(path, 'r') as f:
                config_dict = yaml.safe_load(f)
        else:
            with open(path, 'r') as f:
                config_dict = json.load(f)
        
        # Create sub-configs
        data_config = DataConfig(**config_dict.pop('data', {}))
        backbone_config = BackboneConfig(**config_dict.pop('backbone', {}))
        training_config = TrainingConfig(**config_dict.pop('training', {}))
        mlp_config = MLPConfig(**config_dict.pop('mlp', {}))
        loss_config = LossConfig(**config_dict.pop('loss', {}))
        
        return cls(
            **config_dict,
            data=data_config,
            backbone=backbone_config,
            training=training_config,
            mlp=mlp_config,
            loss=loss_config
        )

# Preset configurations
def get_preset_config(preset: str) -> ExperimentConfig:
    """Get preset configurations for common experiments"""
    
    if preset == "crossvit_finetune":
        return ExperimentConfig(
            experiment_name="crossvit_finetune",
            mode="vision_only",
            backbone=BackboneConfig(
                model_name="crossvit_base_240.in1k",
                pretrained=True,
                freeze_backbone=False
            )
        )
    
    elif preset == "resnet50_frozen":
        return ExperimentConfig(
            experiment_name="resnet50_frozen",
            mode="vision_only",
            backbone=BackboneConfig(
                model_name="resnet50",
                pretrained=True,
                freeze_backbone=True
            ),
            training=TrainingConfig(
                learning_rate=1e-3,
                epochs=30
            )
        )
    
    elif preset == "vit_tabular":
        return ExperimentConfig(
            experiment_name="vit_with_tabular",
            mode="vision_tabular",
            backbone=BackboneConfig(
                model_name="vit_base_patch16_224",
                pretrained=True,
                freeze_backbone=False
            ),
            data=DataConfig(image_size=224)
        )
    
    elif preset == "efficientnet_b0":
        return ExperimentConfig(
            experiment_name="efficientnet_b0",
            mode="vision_only",
            backbone=BackboneConfig(
                model_name="efficientnet_b0",
                pretrained=True,
                freeze_backbone=False
            ),
            training=TrainingConfig(
                optimizer="adamw",
                scheduler="cosine",
                scheduler_params={"T_max": 50}
            )
        )
    
    else:
        raise ValueError(f"Unknown preset: {preset}")
