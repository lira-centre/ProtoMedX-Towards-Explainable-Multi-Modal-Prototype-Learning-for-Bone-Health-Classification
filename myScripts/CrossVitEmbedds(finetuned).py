#!/usr/bin/env python
# coding: utf-8

# In[2]:


from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn, optim
from torch.utils.data import DataLoader
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import os
import pandas as pd
import timm
import torch

IMAGE_DIR = Path('../../Files/Inputs/Images/Processed_Images_Full_Scans')
CSV_PATH = '../../Files/Inputs/Records/Diagnosis.csv'
df = pd.read_csv(CSV_PATH)
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["Finding"], random_state=42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_PATH = "CrossVitEmbedds(finetuned).pth"


# In[3]:


IMAGE_SIZE = 240
BATCH_SIZE = 8
EPOCHS = 50
LR = 1e-6
PATIENCE = 5
patience_counter = 0

train_df.to_csv("../../Files/Inputs/Embeddings/CrossViTTrainingEmbedds(Finetuned).csv", index=False)
test_df.to_csv("../../Files/Inputs/Embeddings/CrossViTTestingEmbedds(Finetuned).csv", index=False)

# Sanity check
assert len(set(train_df["Image"]).intersection(set(test_df["Image"]))) == 0, "Data leakage detected!"


# In[4]:


unique_labels = sorted(train_df["Finding"].unique())
label_map = {label: idx for idx, label in enumerate(unique_labels)}

class XRayDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = IMAGE_DIR / row["Image"]

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to load image: {img_path} -> {e}")
        
        image = self.transform(image)

        label_name = row["Finding"]
        if label_name not in label_map:
            raise ValueError(f"Unknown label '{label_name}' at index {idx}")
        
        label = label_map[label_name]

        if not (0 <= label < len(label_map)):
            raise ValueError(f"Invalid label index: {label} at index {idx}")

        return image, torch.tensor(label, dtype=torch.long)


transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])


# In[5]:


train_ds = XRayDataset(train_df, transform)
test_ds = XRayDataset(test_df, transform)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

model = timm.create_model('crossvit_base_240.in1k', pretrained=True, num_classes=3)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
best_accuracy = 0.0

for epoch in range(EPOCHS):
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
    print(f"Epoch {epoch+1} Train Loss: {total_loss:.4f}")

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

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"Best model saved (accuracy: {accuracy:.2%})")
        patience_counter = 0
    else:
        patience_counter += 1
        print(f"No improvement. Patience counter: {patience_counter}/{PATIENCE}")
        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break


print(f"Training complete. Best model accuracy: {best_accuracy:.2%}")


# In[6]:


TRAIN_SPLIT_PATH = "../../Files/Inputs/Embeddings/CrossViTTrainingEmbedds(Finetuned).csv"
TEST_SPLIT_PATH = "../../Files/Inputs/Embeddings/CrossViTTestingEmbedds(Finetuned).csv"


train_df = pd.read_csv(TRAIN_SPLIT_PATH)
test_df = pd.read_csv(TEST_SPLIT_PATH)

def resolve_path(row):
    return str(IMAGE_DIR / row["Image"])

train_df["Image"] = train_df.apply(resolve_path, axis=1)
test_df["Image"] = test_df.apply(resolve_path, axis=1)


# In[7]:


model = timm.create_model("crossvit_base_240.in1k", pretrained=False, num_classes=3)
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
model.eval().to(device)

def extract_embeddings(df):
    all_rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting embeddings"):
        path = row["Image"]
        label = label_map[row["Finding"]]
        try:
            img = Image.open(path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                features = model.forward_features(img_tensor)
                pooled = model.forward_head(features, pre_logits=True)
                feat = pooled.squeeze().cpu().numpy()
            filename = os.path.basename(path)
            row_data = [filename] + feat.tolist() + [label]
            all_rows.append(row_data)
        except Exception as e:
            print(f"Error processing {path}: {e}")
    num_features = len(all_rows[0]) - 2
    col_names = ["filename"] + [f"feat_{i}" for i in range(num_features)] + ["label"]
    return pd.DataFrame(all_rows, columns=col_names)


# In[8]:


train_embeds = extract_embeddings(train_df)
test_embeds = extract_embeddings(test_df)

for class_name, class_idx in label_map.items():
    train_output_path = "../../Files/Inputs/Embeddings/CrossViT" + class_name + "_Train_Split(Finetuned).csv"
    test_output_path = "../../Files/Inputs/Embeddings/CrossViT" + class_name + "_Test_Split(Finetuned).csv"

    train_embeds[train_embeds["label"] == class_idx].to_csv(train_output_path, index=False)
    test_embeds[test_embeds["label"] == class_idx].to_csv(test_output_path, index=False)

print("Done")

print(f"Saved: {train_output_path}")
print(f"Saved: {test_output_path}")


