"""
Classification models for vision and multi-modal learning
Fixed version with proper multi-task learning support
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple

class MLPBlock(nn.Module):
    """Basic MLP block with optional batch norm and dropout"""
    
    def __init__(self, in_dim, out_dim, activation='relu', 
                 dropout=0.0, use_batch_norm=False):
        super().__init__()
        
        layers = [nn.Linear(in_dim, out_dim)]
        
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(out_dim))
        
        # Add activation
        if activation == 'relu':
            layers.append(nn.ReLU())
        elif activation == 'gelu':
            layers.append(nn.GELU())
        elif activation == 'silu':
            layers.append(nn.SiLU())
        
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)

class CrossViTFineTuner(nn.Module):
    """Direct fine-tuning model for CrossViT (matching original script)"""
    
    def __init__(self, backbone_with_classifier, config):
        super().__init__()
        self.model = backbone_with_classifier.model
        self.config = config
        
    def forward(self, x):
        # For fine-tuning, just return the model's direct output (logits)
        logits = self.model(x)
        
        # Return in expected format
        outputs = {
            'classification': logits
        }
        return outputs

class VisionClassifier(nn.Module):
    """Vision-only classifier for multi-task learning"""
    
    def __init__(self, backbone, config):
        super().__init__()
        self.backbone = backbone
        self.config = config
        
        # Check if this is a BackboneWithClassifier (for fine-tuning)
        if hasattr(backbone, 'model') and hasattr(backbone.model, 'head'):
            # This is for fine-tuning - we'll replace the head
            self.is_finetuning = True
            feature_dim = backbone.get_feature_dim()
        else:
            self.is_finetuning = False
            feature_dim = backbone.get_feature_dim()
        
        # Build MLP layers
        mlp_layers = []
        in_dim = feature_dim
        
        for i, (hidden_dim, dropout) in enumerate(zip(
            config.mlp.hidden_dims, 
            config.mlp.dropout_rates
        )):
            mlp_layers.append(
                MLPBlock(
                    in_dim, hidden_dim,
                    activation=config.mlp.activation,
                    dropout=dropout,
                    use_batch_norm=config.mlp.use_batch_norm
                )
            )
            in_dim = hidden_dim
        
        self.mlp = nn.Sequential(*mlp_layers) if mlp_layers else nn.Identity()
        
        # Task-specific heads
        self.heads = nn.ModuleDict()
        
        if config.task in ['multi_task', 'regression_only']:
            self.heads['TScore'] = nn.Linear(in_dim, 1)
        
        if config.task in ['multi_task', 'classification_only']:
            self.heads['diagnosis'] = nn.Linear(in_dim, 3)
    
    def forward(self, x):
        # Extract features properly
        if self.is_finetuning:
            # Get features without the classification head
            features = self.backbone(x, return_features=True)
        else:
            features = self.backbone(x)
        
        # Pass through MLP
        features = self.mlp(features)
        
        outputs = {}
        
        # Task-specific outputs (matching original script names)
        if 'TScore' in self.heads:
            outputs['TScore'] = self.heads['TScore'](features)
        
        if 'diagnosis' in self.heads:
            outputs['diagnosis'] = self.heads['diagnosis'](features)
        
        return outputs

class VisionTabularClassifier(nn.Module):
    """Multi-modal classifier combining vision and tabular data"""
    
    def __init__(self, backbone, config, tabular_dim):
        super().__init__()
        self.backbone = backbone
        self.config = config
        
        # Get feature dimensions
        vision_dim = backbone.get_feature_dim()
        
        # Vision feature processing
        self.vision_mlp = MLPBlock(
            vision_dim, config.mlp.hidden_dims[0] // 2,
            activation=config.mlp.activation,
            dropout=config.mlp.dropout_rates[0],
            use_batch_norm=config.mlp.use_batch_norm
        )
        
        # Tabular feature processing
        self.tabular_mlp = MLPBlock(
            tabular_dim, config.mlp.hidden_dims[0] // 2,
            activation=config.mlp.activation,
            dropout=config.mlp.dropout_rates[0],
            use_batch_norm=config.mlp.use_batch_norm
        )
        
        # Combined feature processing
        combined_dim = config.mlp.hidden_dims[0]
        mlp_layers = []
        
        for i in range(1, len(config.mlp.hidden_dims)):
            mlp_layers.append(
                MLPBlock(
                    combined_dim,
                    config.mlp.hidden_dims[i],
                    activation=config.mlp.activation,
                    dropout=config.mlp.dropout_rates[i] if i < len(config.mlp.dropout_rates) else 0.0,
                    use_batch_norm=config.mlp.use_batch_norm
                )
            )
            combined_dim = config.mlp.hidden_dims[i]
        
        self.combined_mlp = nn.Sequential(*mlp_layers) if mlp_layers else nn.Identity()
        
        # Task heads (matching original script names)
        self.heads = nn.ModuleDict()
        
        if config.task in ['multi_task', 'regression_only']:
            self.heads['TScore'] = nn.Linear(combined_dim, 1)
        
        if config.task in ['multi_task', 'classification_only']:
            self.heads['diagnosis'] = nn.Linear(combined_dim, 3)
    
    def forward(self, inputs):
        if isinstance(inputs, dict):
            image = inputs['image']
            tabular = inputs['tabular']
        else:
            image, tabular = inputs
        
        # Process vision features
        vision_features = self.backbone(image)
        vision_features = self.vision_mlp(vision_features)
        
        # Process tabular features
        tabular_features = self.tabular_mlp(tabular)
        
        # Combine features
        combined = torch.cat([vision_features, tabular_features], dim=1)
        features = self.combined_mlp(combined)
        
        outputs = {}
        
        # Task-specific outputs
        if 'TScore' in self.heads:
            outputs['TScore'] = self.heads['TScore'](features)
        
        if 'diagnosis' in self.heads:
            outputs['diagnosis'] = self.heads['diagnosis'](features)
        
        return outputs

class MLPFromEmbeddings(nn.Module):
    """MLP classifier for pre-extracted embeddings"""
    
    def __init__(self, input_dim, config):
        super().__init__()
        self.config = config
        
        # Build MLP
        layers = []
        in_dim = input_dim
        
        for hidden_dim, dropout in zip(config.mlp.hidden_dims, config.mlp.dropout_rates):
            layers.append(
                MLPBlock(
                    in_dim, hidden_dim,
                    activation=config.mlp.activation,
                    dropout=dropout,
                    use_batch_norm=config.mlp.use_batch_norm
                )
            )
            in_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers) if layers else nn.Identity()
        
        # Task heads
        self.heads = nn.ModuleDict()
        
        if config.task in ['multi_task', 'regression_only']:
            self.heads['TScore'] = nn.Linear(in_dim, 1)
        
        if config.task in ['multi_task', 'classification_only']:
            self.heads['diagnosis'] = nn.Linear(in_dim, 3)
    
    def forward(self, x):
        features = self.mlp(x)
        
        outputs = {}
        
        if 'TScore' in self.heads:
            outputs['TScore'] = self.heads['TScore'](features)
        
        if 'diagnosis' in self.heads:
            outputs['diagnosis'] = self.heads['diagnosis'](features)
        
        return outputs

# Loss functions
class FocalLoss(nn.Module):
    """Focal loss for addressing class imbalance"""
    
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            focal_loss = alpha_t * focal_loss
        
        return focal_loss.mean()

def get_loss_function(config):
    """Get loss function based on configuration"""
    losses = {}
    
    if config.task in ['multi_task', 'classification_only']:
        if config.loss.classification_loss == 'categorical_crossentropy':
            losses['diagnosis'] = nn.CrossEntropyLoss()
        elif config.loss.classification_loss == 'focal_loss':
            losses['diagnosis'] = FocalLoss(gamma=config.loss.focal_gamma)
    
    if config.task in ['multi_task', 'regression_only']:
        if config.loss.regression_loss == 'mse':
            losses['TScore'] = nn.MSELoss()
        elif config.loss.regression_loss == 'mae':
            losses['TScore'] = nn.L1Loss()
        elif config.loss.regression_loss == 'huber':
            losses['TScore'] = nn.HuberLoss()
    
    return losses

def create_model(config, backbone=None, tabular_dim=None, embedding_dim=None):
    """Factory function to create models"""
    
    if embedding_dim is not None:
        # Create MLP from embeddings
        return MLPFromEmbeddings(embedding_dim, config)
    
    # Special handling for CrossViT fine-tuning to match original
    elif (config.backbone.model_name == "crossvit_base_240.in1k" and 
          not config.backbone.freeze_backbone and
          config.task == "classification_only" and
          hasattr(backbone, 'model')):
        # Use direct fine-tuning like original script
        return CrossViTFineTuner(backbone, config)
    
    elif config.mode == "vision_only":
        return VisionClassifier(backbone, config)
    
    elif config.mode == "vision_tabular":
        if tabular_dim is None:
            raise ValueError("tabular_dim must be provided for vision_tabular mode")
        return VisionTabularClassifier(backbone, config, tabular_dim)
    
    else:
        raise ValueError(f"Unknown mode: {config.mode}")