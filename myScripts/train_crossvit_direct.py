#!/usr/bin/env python
"""
Direct CrossViT training script that matches the original exactly
This bypasses the unified framework wrappers for CrossViT
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import timm

# Configuration
IMAGE_SIZE = 240
BATCH_SIZE = 8
EPOCHS = 50
LR = 1e-6
PATIENCE = 5

# Paths - update these to match your setup
BASE_PATH = "/mmfs1/scratch/hpc/46/lopezpel/ICCV/ICCV25/TScoresAveragesOnly/Files"
IMAGE_DIR = Path(os.path.join(BASE_PATH, "Inputs/Images/Processed_Images_Full_Scans"))
CSV_PATH = os.path.join(BASE_PATH, "Inputs/Records/Diagnosis.csv")
EMBEDDING_FOLDER = os.path.join(BASE_PATH, "Inputs/Embeddings")
MODEL_SAVE_PATH = "checkpoints/crossvit_direct_finetuned.pth"

# Ensure directories exist
os.makedirs("checkpoints", exist_ok=True)
os.makedirs(EMBEDDING_FOLDER, exist_ok=True)

# Load data
df = pd.read_csv(CSV_PATH)
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["Finding"], random_state=42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")
print(f"Train samples: {len(train_df)}, Test samples: {len(test_df)}")

# Save train/test splits
train_df.to_csv(os.path.join(EMBEDDING_FOLDER, "CrossViTTrainingEmbedds(Finetuned).csv"), index=False)
test_df.to_csv(os.path.join(EMBEDDING_FOLDER, "CrossViTTestingEmbedds(Finetuned).csv"), index=False)

# Create label mapping
unique_labels = sorted(train_df["Finding"].unique())
label_map = {label: idx for idx, label in enumerate(unique_labels)}
print(f"Label mapping: {label_map}")

# Dataset class
class XRayDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = IMAGE_DIR / row["Image"]
        
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        
        label = label_map[row["Finding"]]
        return image, torch.tensor(label, dtype=torch.long)

# Transforms
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Create datasets and loaders
train_ds = XRayDataset(train_df, transform)
test_ds = XRayDataset(test_df, transform)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=1)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=1)

# Create model - EXACTLY like original
model = timm.create_model('crossvit_base_240.in1k', pretrained=True, num_classes=3)
model = model.to(device)

# Training setup
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
best_accuracy = 0.0
patience_counter = 0

# Training loop
print("\nStarting training...")
for epoch in range(EPOCHS):
    # Training
    model.train()
    total_loss = 0
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1} Train Loss: {avg_loss:.4f}")
    
    # Evaluation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total
    print(f"Epoch {epoch+1} Test Accuracy: {accuracy:.2%}")
    
    # Save best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"[SAVED] Best model saved (accuracy: {accuracy:.2%})")
        patience_counter = 0
    else:
        patience_counter += 1
        print(f"No improvement. Patience counter: {patience_counter}/{PATIENCE}")
        if patience_counter >= PATIENCE:
            print("[EARLY STOPPING] Triggered.")
            break

print(f"\nTraining complete. Best accuracy: {best_accuracy:.2%}")

# Extract embeddings
print("\nExtracting embeddings...")

# Reload splits
train_df = pd.read_csv(os.path.join(EMBEDDING_FOLDER, "CrossViTTrainingEmbedds(Finetuned).csv"))
test_df = pd.read_csv(os.path.join(EMBEDDING_FOLDER, "CrossViTTestingEmbedds(Finetuned).csv"))

# Update paths
train_df["Image"] = train_df["Image"].apply(lambda x: str(IMAGE_DIR / x))
test_df["Image"] = test_df["Image"].apply(lambda x: str(IMAGE_DIR / x))

# Load best model
model = timm.create_model("crossvit_base_240.in1k", pretrained=False, num_classes=3)
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
model.eval().to(device)

def extract_embeddings(df):
    all_rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting embeddings"):
        path = row["Image"]
        label = label_map[row["Finding"]]
        
        img = Image.open(path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            features = model.forward_features(img_tensor)
            pooled = model.forward_head(features, pre_logits=True)
            feat = pooled.squeeze().cpu().numpy()
        
        filename = os.path.basename(path)
        row_data = [filename] + feat.tolist() + [label]
        all_rows.append(row_data)
    
    num_features = len(all_rows[0]) - 2
    col_names = ["filename"] + [f"feat_{i}" for i in range(num_features)] + ["label"]
    return pd.DataFrame(all_rows, columns=col_names)

# Extract embeddings
train_embeds = extract_embeddings(train_df)
test_embeds = extract_embeddings(test_df)

# Save embeddings by class
for class_name, class_idx in label_map.items():
    train_path = os.path.join(EMBEDDING_FOLDER, f"CrossViT{class_name}_Train_Split(Finetuned).csv")
    test_path = os.path.join(EMBEDDING_FOLDER, f"CrossViT{class_name}_Test_Split(Finetuned).csv")
    
    train_embeds[train_embeds["label"] == class_idx].to_csv(train_path, index=False)
    test_embeds[test_embeds["label"] == class_idx].to_csv(test_path, index=False)
    
    print(f"Saved: {train_path}")
    print(f"Saved: {test_path}")

print("\nDone! Now you can run: python main.py --use_embeddings")
