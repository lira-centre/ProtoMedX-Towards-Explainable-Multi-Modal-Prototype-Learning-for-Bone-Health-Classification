"""
Data loading and preprocessing utilities
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch
from typing import Tuple, Optional, Dict

class XRayDataset(Dataset):
    """Dataset for X-ray images"""
    
    def __init__(self, dataframe, image_dir, transform, label_map):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.label_map = label_map
    
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = self.image_dir / row["Image"]
        
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to load image: {img_path} -> {e}")
        
        image = self.transform(image)
        
        label_name = row["Finding"]
        if label_name not in self.label_map:
            raise ValueError(f"Unknown label '{label_name}' at index {idx}")
        
        label = self.label_map[label_name]
        
        return image, torch.tensor(label, dtype=torch.long)

class XRayWithTabularDataset(Dataset):
    """Dataset for X-ray images with tabular features"""
    
    def __init__(self, dataframe, image_dir, transform, label_map, 
                 tabular_features, scaler=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.label_map = label_map
        self.tabular_features = tabular_features
        self.scaler = scaler
    
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        
        # Load image
        img_path = self.image_dir / row["Image"]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to load image: {img_path} -> {e}")
        
        image = self.transform(image)
        
        # Get tabular features
        tabular = row[self.tabular_features].values.astype(np.float32)
        if self.scaler is not None:
            tabular = self.scaler.transform(tabular.reshape(1, -1))[0]
        
        # Get label
        label_name = row["Finding"]
        label = self.label_map[label_name]
        
        # Also get T-score if available for regression
        result = {
            'image': image,
            'tabular': torch.tensor(tabular, dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.long)
        }
        
        # Add T-score if available
        if 'AvergeT-Score' in row:
            result['t_score'] = torch.tensor(row['AvergeT-Score'], dtype=torch.float32)
        
        return result

def tscore_to_class(t: float, return_id: bool = False):
    """Convert T-score to diagnosis class"""
    if t > -1:
        label, idx = "Normal", 0
    elif -2.5 < t <= -1:
        label, idx = "Osteopenia", 1
    else:
        label, idx = "Osteoporosis", 2
    return idx if return_id else label

def get_transforms(config, is_train=True):
    """Get image transforms based on configuration"""
    if is_train:
        transform_list = [
            transforms.Resize((config.data.image_size, config.data.image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ]
    else:
        transform_list = [
            transforms.Resize((config.data.image_size, config.data.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ]
    
    return transforms.Compose(transform_list)

def load_diagnosis_data(config):
    """Load diagnosis data and create train/test split"""
    df = pd.read_csv(config.data.csv_path)
    
    # Create train/test split
    train_df, test_df = train_test_split(
        df, 
        test_size=config.data.test_size,
        stratify=df["Finding"],
        random_state=config.data.random_seed
    )
    
    # Create label mapping
    unique_labels = sorted(df["Finding"].unique())
    label_map = {label: idx for idx, label in enumerate(unique_labels)}
    
    return train_df, test_df, label_map

def load_tabular_features(config, train_df, test_df):
    """Load and preprocess tabular features - MATCHING ORIGINAL SCRIPT"""
    # Load patient data with T-scores
    labels_df = pd.read_csv(config.data.label_csv)
    
    print(f"\nLoading tabular features from {config.data.label_csv}")
    print(f"Labels dataframe shape: {labels_df.shape}")
    print(f"Available columns: {list(labels_df.columns)}")
    
    # Merge with image data
    train_df = train_df.merge(labels_df, left_on="Image", right_on="image", how="inner")
    test_df = test_df.merge(labels_df, left_on="Image", right_on="image", how="inner")
    
    print(f"\nAfter merge:")
    print(f"Train dataframe shape: {train_df.shape}")
    print(f"Test dataframe shape: {test_df.shape}")
    
    # Define excluded features - EXACTLY MATCHING ORIGINAL SCRIPT
    excluded_label_features = {
        "pat_handle", "image", "zsco_bmd_ya_L1bmd", "zsco_bmd_ya_L2bmd", 
        "zsco_bmd_ya_L3bmd", "zsco_bmd_ya_L4bmd", "AvergeT-Score", "Label"
    }
    
    # Also exclude columns from the diagnosis CSV merge
    excluded_features = excluded_label_features | {
        "Image", "Finding", "TrainTestMembership", "filename", "label",
        "Diagnosis", "DiagnosisID"
    }
    
    # Get all columns and filter out excluded ones
    all_cols = set(train_df.columns)
    feature_cols = [c for c in all_cols if c not in excluded_features]
    
    print(f"\nAll columns after merge: {sorted(all_cols)}")
    print(f"Excluded columns: {sorted(excluded_features)}")
    print(f"Potential feature columns: {sorted(feature_cols)}")
    
    # Select only numeric columns from the remaining features
    numeric_features = []
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(train_df[col]):
            numeric_features.append(col)
    
    print(f"\nNumeric feature columns to use: {sorted(numeric_features)}")
    print(f"Number of features: {len(numeric_features)}")
    
    if not numeric_features:
        print("\nWARNING: No numeric features found! Creating dummy feature.")
        train_df['dummy_feature'] = 1.0
        test_df['dummy_feature'] = 1.0
        numeric_features = ['dummy_feature']
    
    # Fit scaler on training data
    scaler = StandardScaler()
    train_features = train_df[numeric_features].values.astype('float32')
    
    # Handle any NaN values
    train_features = np.nan_to_num(train_features, nan=0.0)
    test_features = test_df[numeric_features].values.astype('float32')
    test_features = np.nan_to_num(test_features, nan=0.0)
    
    scaler.fit(train_features)
    
    print(f"\nFeature statistics:")
    print(f"Train features shape: {train_features.shape}")
    print(f"Test features shape: {test_features.shape}")
    
    return train_df, test_df, numeric_features, scaler

def create_data_loaders(config, train_df, test_df, label_map, 
                       tabular_features=None, scaler=None):
    """Create data loaders based on configuration"""
    
    # Get transforms
    train_transform = get_transforms(config, is_train=True)
    test_transform = get_transforms(config, is_train=False)
    
    if config.mode == "vision_only":
        # Create vision-only datasets
        train_dataset = XRayDataset(train_df, config.data.image_dir, 
                                   train_transform, label_map)
        test_dataset = XRayDataset(test_df, config.data.image_dir,
                                  test_transform, label_map)
    else:
        # Create vision+tabular datasets
        train_dataset = XRayWithTabularDataset(
            train_df, config.data.image_dir, train_transform,
            label_map, tabular_features, scaler
        )
        test_dataset = XRayWithTabularDataset(
            test_df, config.data.image_dir, test_transform,
            label_map, tabular_features, scaler
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=1,  # Reduced from 4 to avoid warning
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=1,  # Reduced from 4 to avoid warning
        pin_memory=True
    )
    
    return train_loader, test_loader

def load_embedding_data(config):
    """Load pre-extracted embeddings for MLP training"""
    frames = []
    embsets = [
        ("Normal", "CrossViTNormal"),
        ("Osteopenia", "CrossViTOsteopenia"), 
        ("Osteoporosis", "CrossViTOsteoporosis"),
    ]
    
    for human_lbl, file_stub in embsets:
        for split in ["Train", "Test"]:
            fp = os.path.join(config.data.embedding_folder,
                            f"{file_stub}_{split}_Split(Finetuned).csv")
            if os.path.exists(fp):
                df = pd.read_csv(fp)
                df["TrainTestMembership"] = split
                frames.append(df)
            else:
                print(f"Warning: Expected embedding file not found: {fp}")
    
    if not frames:
        raise ValueError("No embedding files found! Please check the embedding folder path.")
    
    emb_df = pd.concat(frames, ignore_index=True)
    
    return emb_df