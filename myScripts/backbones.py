"""
Backbone models for feature extraction
"""
import torch
import torch.nn as nn
import timm
from typing import Tuple, Optional

class BackboneModel(nn.Module):
    """Wrapper for timm backbone models"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Create the backbone model
        self.model = timm.create_model(
            config.backbone.model_name,
            pretrained=config.backbone.pretrained,
            num_classes=0  # Remove classifier head
        )
        
        # Get feature dimension
        self.feature_dim = self.model.num_features
        
        # Optionally freeze backbone
        if config.backbone.freeze_backbone:
            self.freeze_backbone()
        
        # Add dropout if specified
        if config.backbone.dropout_rate > 0:
            self.dropout = nn.Dropout(config.backbone.dropout_rate)
        else:
            self.dropout = None
    
    def freeze_backbone(self):
        """Freeze all backbone parameters"""
        for param in self.model.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze all backbone parameters"""
        for param in self.model.parameters():
            param.requires_grad = True
    
    def forward(self, x):
        """Extract features from input images"""
        features = self.model(x)
        if self.dropout is not None:
            features = self.dropout(features)
        return features
    
    def get_feature_dim(self):
        """Get the output feature dimension"""
        return self.feature_dim

class BackboneWithClassifier(nn.Module):
    """Backbone model with classification head for fine-tuning"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Create the full model with classification head
        self.model = timm.create_model(
            config.backbone.model_name,
            pretrained=config.backbone.pretrained,
            num_classes=config.backbone.num_classes
        )
        
        # Store feature extractor separately for embedding extraction
        self.feature_extractor = timm.create_model(
            config.backbone.model_name,
            pretrained=False,
            num_classes=0
        )
        
        self.feature_dim = self.feature_extractor.num_features
        
        if config.backbone.freeze_backbone:
            self.freeze_backbone()
    
    def freeze_backbone(self):
        """Freeze backbone but keep classifier trainable"""
        # Freeze all parameters first
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Unfreeze classifier
        if hasattr(self.model, 'fc'):
            for param in self.model.fc.parameters():
                param.requires_grad = True
        elif hasattr(self.model, 'classifier'):
            for param in self.model.classifier.parameters():
                param.requires_grad = True
        elif hasattr(self.model, 'head'):
            for param in self.model.head.parameters():
                param.requires_grad = True
    
    def forward(self, x, return_features=False):
        """Forward pass with optional feature extraction"""
        if return_features:
            # Extract features without classification head
            features = self.model.forward_features(x)
            # Global pooling if needed
            if len(features.shape) > 2:
                features = self.model.forward_head(features, pre_logits=True)
            return features
        else:
            return self.model(x)
    
    def extract_features(self, x):
        """Extract features for embedding"""
        self.model.eval()
        with torch.no_grad():
            features = self.model.forward_features(x)
            if len(features.shape) > 2:
                features = self.model.forward_head(features, pre_logits=True)
        return features
    
    def get_feature_dim(self):
        """Get the output feature dimension"""
        return self.feature_dim
    
    def load_pretrained_backbone(self, checkpoint_path):
        """Load pretrained backbone weights"""
        # Fix for PyTorch 2.6: explicitly set weights_only=False
        state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        self.model.load_state_dict(state_dict, strict=False)
        # Sync feature extractor
        self.feature_extractor.load_state_dict(
            {k: v for k, v in state_dict.items() if 'fc' not in k and 'classifier' not in k and 'head' not in k},
            strict=False
        )

def create_backbone(config, for_finetuning=False):
    """Factory function to create backbone models"""
    if for_finetuning:
        return BackboneWithClassifier(config)
    else:
        return BackboneModel(config)

def get_supported_models():
    """Get list of supported timm models"""
    # Popular models that work well for medical imaging
    return [
        # Vision Transformers
        "vit_base_patch16_224",
        "vit_large_patch16_224", 
        "vit_base_patch32_224",
        "deit_base_patch16_224",
        "swin_base_patch4_window7_224",
        
        # CrossViT
        "crossvit_base_240.in1k",
        "crossvit_small_240",
        "crossvit_18_240",
        
        # ConvNets
        "resnet50",
        "resnet101", 
        "resnet152",
        "resnext50_32x4d",
        "efficientnet_b0",
        "efficientnet_b1",
        "efficientnet_b2",
        "efficientnet_b3",
        "efficientnet_b4",
        "densenet121",
        "densenet169",
        
        # Hybrid models
        "convnext_base",
        "convnext_small",
        "convnext_tiny",
    ]
