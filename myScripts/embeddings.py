"""
Embedding extraction utilities
"""
import os
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Dict, List, Optional

def extract_embeddings_from_model(model, data_loader, device, config):
    """Extract embeddings from a trained model"""
    model.eval()
    
    all_embeddings = []
    all_labels = []
    all_filenames = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Extracting embeddings"):
            if isinstance(batch, dict):
                images = batch['image'].to(device)
                labels = batch['label']
            else:
                images, labels = batch
                images = images.to(device)
            
            # Extract features
            if hasattr(model, 'extract_features'):
                features = model.extract_features(images)
            else:
                features = model(images, return_features=True)
            
            all_embeddings.append(features.cpu().numpy())
            all_labels.extend(labels.numpy())
            
            # Get filenames if available
            if hasattr(data_loader.dataset, 'dataframe'):
                idx_start = len(all_filenames)
                idx_end = idx_start + len(labels)
                filenames = data_loader.dataset.dataframe.iloc[idx_start:idx_end]['Image'].values
                all_filenames.extend(filenames)
    
    # Concatenate all embeddings
    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = np.array(all_labels)
    
    return embeddings, labels, all_filenames

def extract_embeddings_from_dataframe(model, df, image_dir, transform, 
                                    label_map, device, batch_size=32):
    """Extract embeddings from a dataframe of image paths"""
    model.eval()
    
    all_embeddings = []
    all_labels = []
    all_filenames = []
    
    # Process in batches
    for i in tqdm(range(0, len(df), batch_size), desc="Extracting embeddings"):
        batch_df = df.iloc[i:i+batch_size]
        batch_images = []
        batch_labels = []
        batch_filenames = []
        
        for _, row in batch_df.iterrows():
            # Load image
            img_path = Path(image_dir) / row["Image"]
            try:
                image = Image.open(img_path).convert("RGB")
                image = transform(image)
                batch_images.append(image)
                
                # Get label
                label = label_map[row["Finding"]]
                batch_labels.append(label)
                batch_filenames.append(row["Image"])
                
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                continue
        
        if batch_images:
            # Stack images and move to device
            images = torch.stack(batch_images).to(device)
            
            with torch.no_grad():
                # Extract features
                if hasattr(model, 'extract_features'):
                    features = model.extract_features(images)
                else:
                    features = model(images, return_features=True)
                
                all_embeddings.append(features.cpu().numpy())
                all_labels.extend(batch_labels)
                all_filenames.extend(batch_filenames)
    
    # Concatenate results
    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = np.array(all_labels)
    
    return embeddings, labels, all_filenames

def save_embeddings(embeddings, labels, filenames, save_path, 
                   label_names=None, split_by_class=False):
    """Save extracted embeddings to CSV files"""
    
    # Ensure save_path directory exists
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Create dataframe
    num_features = embeddings.shape[1]
    columns = ["filename"] + [f"feat_{i}" for i in range(num_features)] + ["label"]
    
    data = []
    for emb, label, filename in zip(embeddings, labels, filenames):
        row = [filename] + emb.tolist() + [label]
        data.append(row)
    
    df = pd.DataFrame(data, columns=columns)
    
    if split_by_class and label_names is not None:
        # Save separate files for each class
        for class_idx, class_name in enumerate(label_names):
            class_df = df[df["label"] == class_idx]
            class_path = save_path.replace(".csv", f"_{class_name}.csv")
            class_df.to_csv(class_path, index=False)
            print(f"Saved {len(class_df)} embeddings to {class_path}")
    else:
        # Save all embeddings in one file
        df.to_csv(save_path, index=False)
        print(f"Saved {len(df)} embeddings to {save_path}")
    
    return df

def extract_and_save_embeddings(config, model, train_loader, test_loader, 
                               device, label_names):
    """Extract and save embeddings for train and test sets"""
    
    # Extract train embeddings
    print("Extracting training embeddings...")
    train_embeddings, train_labels, train_filenames = extract_embeddings_from_model(
        model, train_loader, device, config
    )
    
    # Extract test embeddings
    print("Extracting test embeddings...")
    test_embeddings, test_labels, test_filenames = extract_embeddings_from_model(
        model, test_loader, device, config
    )
    
    # Save embeddings
    base_name = config.backbone.model_name.replace("/", "_")
    embedding_dir = Path(config.data.embedding_folder)
    embedding_dir.mkdir(parents=True, exist_ok=True)
    
    if config.mode == "vision_tabular":
        base_name += "_with_tabular"
    
    # Save by class if using CrossViT (for compatibility)
    if "crossvit" in config.backbone.model_name.lower():
        for split, embeddings, labels, filenames in [
            ("Train", train_embeddings, train_labels, train_filenames),
            ("Test", test_embeddings, test_labels, test_filenames)
        ]:
            for class_idx, class_name in enumerate(label_names):
                mask = labels == class_idx
                class_embeddings = embeddings[mask]
                class_labels = labels[mask]
                class_filenames = [f for f, m in zip(filenames, mask) if m]
                
                save_path = embedding_dir / f"CrossViT{class_name}_{split}_Split(Finetuned).csv"
                save_embeddings(
                    class_embeddings, class_labels, class_filenames,
                    str(save_path), split_by_class=False
                )
    else:
        # Save all embeddings together for other models
        train_path = embedding_dir / f"{base_name}_train_embeddings.csv"
        test_path = embedding_dir / f"{base_name}_test_embeddings.csv"
        
        save_embeddings(
            train_embeddings, train_labels, train_filenames,
            str(train_path), label_names, split_by_class=True
        )
        
        save_embeddings(
            test_embeddings, test_labels, test_filenames,
            str(test_path), label_names, split_by_class=True
        )
    
    return train_embeddings, test_embeddings

def load_embeddings(config, embedding_files: Optional[List[str]] = None):
    """Load pre-extracted embeddings from files"""
    
    if embedding_files is None:
        # Use default CrossViT embeddings
        return load_crossvit_embeddings(config)
    
    # Load custom embedding files
    frames = []
    for file_path in embedding_files:
        df = pd.read_csv(file_path)
        frames.append(df)
    
    combined_df = pd.concat(frames, ignore_index=True)
    
    # Extract features and labels
    feature_cols = [c for c in combined_df.columns if c.startswith('feat_')]
    X = combined_df[feature_cols].values.astype('float32')
    y = combined_df['label'].values
    
    return X, y, combined_df

def load_crossvit_embeddings(config):
    """Load CrossViT embeddings (for backward compatibility)"""
    from data_utils import load_embedding_data, tscore_to_class
    from sklearn.preprocessing import LabelEncoder
    
    # Load embedding data
    emb_df = load_embedding_data(config)
    
    # Debug: Check what's in the dataframe
    print(f"Embedding dataframe shape: {emb_df.shape}")
    print(f"Columns in embedding data: {list(emb_df.columns)[:20]}...")
    
    # Load the labels CSV with T-scores - EXACTLY like the original script
    labels_df = pd.read_csv(config.data.label_csv)[["image", "AvergeT-Score"]]
    print(f"Loaded T-scores from {config.data.label_csv}")
    print(f"Labels dataframe shape: {labels_df.shape}")
    
    # Merge based on filename/image columns - EXACTLY like the original script
    df = emb_df.merge(labels_df, left_on="filename", right_on="image", how="inner")
    print(f"Merged embeddings with T-scores. New shape: {df.shape}")
    
    # Check if merge was successful
    if len(df) == 0:
        raise ValueError("Merge resulted in empty dataframe! Check if 'filename' in embeddings matches 'image' in labels.")
    
    if 'AvergeT-Score' not in df.columns:
        raise ValueError("AvergeT-Score column missing after merge!")
    
    # Convert T-scores into diagnosis - EXACTLY like the original script
    df["Diagnosis"] = df["AvergeT-Score"].apply(tscore_to_class)
    
    LABEL_ENCODER = LabelEncoder()
    df["DiagnosisID"] = LABEL_ENCODER.fit_transform(df["Diagnosis"])
    
    print(f"T-score range: [{df['AvergeT-Score'].min():.2f}, {df['AvergeT-Score'].max():.2f}]")
    print(f"Diagnosis distribution:")
    print(df['Diagnosis'].value_counts())
    
    # Define non-feature columns - EXACTLY like the original script
    NON_FEATURE_COLS = {"filename", "TrainTestMembership", "image", "AvergeT-Score", "Diagnosis", "DiagnosisID", "label"}
    
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    
    print(f"Found {len(feature_cols)} feature columns")
    
    # Split train/test
    train_mask = df['TrainTestMembership'] == 'Train'
    
    X_train = df[train_mask][feature_cols].values.astype('float32')
    X_test = df[~train_mask][feature_cols].values.astype('float32')
    
    # Use DiagnosisID as the target
    y_train = df[train_mask]['DiagnosisID'].values
    y_test = df[~train_mask]['DiagnosisID'].values
    
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    return (X_train, y_train), (X_test, y_test), df

# FIXED VERSION - Added by apply_fixes.py

def load_crossvit_embeddings_fixed(config):
    """Load CrossViT embeddings - FIXED to match original script"""
    from data_utils import load_embedding_data, tscore_to_class
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    import pandas as pd
    import numpy as np
    
    # Load embedding data
    emb_df = load_embedding_data(config)
    
    # Load the labels CSV with T-scores
    labels_df = pd.read_csv(config.data.label_csv)[["image", "AvergeT-Score"]]
    
    # Merge based on filename/image columns - EXACTLY like the original
    df = emb_df.merge(labels_df, left_on="filename", right_on="image", how="inner")
    
    # Convert T-scores into diagnosis
    df["Diagnosis"] = df["AvergeT-Score"].apply(tscore_to_class)
    
    LABEL_ENCODER = LabelEncoder()
    df["DiagnosisID"] = LABEL_ENCODER.fit_transform(df["Diagnosis"])
    
    # Define non-feature columns - EXACTLY like the original
    NON_FEATURE_COLS = {"filename", "TrainTestMembership", "image", "AvergeT-Score", "Diagnosis", "DiagnosisID", "label"}
    
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    
    # CRITICAL FIX: The original script does NOT use TrainTestMembership!
    # Extract features - all data together first
    X_raw = df[feature_cols].values.astype('float32')
    
    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    
    # Get T-scores and diagnosis IDs
    y_tscore = df["AvergeT-Score"].values.astype("float32")
    y_diagnosis_id = df["DiagnosisID"].values
    
    # CRITICAL: Use train_test_split like the original, NOT TrainTestMembership
    X_train, X_test, y_train_tscore, y_test_tscore, y_train_id, y_test_id = train_test_split(
        X, y_tscore, y_diagnosis_id, 
        test_size=0.20, 
        random_state=42, 
        stratify=y_diagnosis_id
    )
    
    return (X_train, y_train_id), (X_test, y_test_id), df


# FIXED VERSION - Added by apply_fixes.py

def load_crossvit_embeddings_fixed(config):
    """Load CrossViT embeddings - FIXED to match original script"""
    from data_utils import load_embedding_data, tscore_to_class
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    import pandas as pd
    import numpy as np
    
    # Load embedding data
    emb_df = load_embedding_data(config)
    
    # Load the labels CSV with T-scores
    labels_df = pd.read_csv(config.data.label_csv)[["image", "AvergeT-Score"]]
    
    # Merge based on filename/image columns - EXACTLY like the original
    df = emb_df.merge(labels_df, left_on="filename", right_on="image", how="inner")
    
    # Convert T-scores into diagnosis
    df["Diagnosis"] = df["AvergeT-Score"].apply(tscore_to_class)
    
    LABEL_ENCODER = LabelEncoder()
    df["DiagnosisID"] = LABEL_ENCODER.fit_transform(df["Diagnosis"])
    
    # Define non-feature columns - EXACTLY like the original
    NON_FEATURE_COLS = {"filename", "TrainTestMembership", "image", "AvergeT-Score", "Diagnosis", "DiagnosisID", "label"}
    
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    
    # CRITICAL FIX: The original script does NOT use TrainTestMembership!
    # Extract features - all data together first
    X_raw = df[feature_cols].values.astype('float32')
    
    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    
    # Get T-scores and diagnosis IDs
    y_tscore = df["AvergeT-Score"].values.astype("float32")
    y_diagnosis_id = df["DiagnosisID"].values
    
    # CRITICAL: Use train_test_split like the original, NOT TrainTestMembership
    X_train, X_test, y_train_tscore, y_test_tscore, y_train_id, y_test_id = train_test_split(
        X, y_tscore, y_diagnosis_id, 
        test_size=0.20, 
        random_state=42, 
        stratify=y_diagnosis_id
    )
    
    return (X_train, y_train_id), (X_test, y_test_id), df
