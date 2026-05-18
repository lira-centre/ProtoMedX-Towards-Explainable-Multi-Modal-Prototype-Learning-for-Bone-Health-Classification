#!/usr/bin/env python
# coding: utf-8

# # Imports and setup

# In[7]:


import os, gc, warnings, random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, mean_squared_error, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt


LABEL_CSV   = "../../../Files/Inputs/Records/PatientsWithAverageT-Scores.csv"
EMB_FOLDER  = "../../../Files/Inputs/Embeddings"

EMBSETS     = [
    ("Normal",       "CrossViTNormal"),
    ("Osteopenia",   "CrossViTOsteopenia"),
    ("Osteoporosis", "CrossViTOsteoporosis"),
]

# GPT said this would make it more deterministic,so we can get the same results each time. It was wrong :(
os.environ["PYTHONHASHSEED"] = "42"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)


# # Functions

# In[8]:


# Load data
def load_data():
    frames = []
    for human_lbl, file_stub in EMBSETS:
        for split in ["Train", "Test"]:
            fp = os.path.join(EMB_FOLDER,f"{file_stub}_{split}_Split(Finetuned).csv")
            df = pd.read_csv(fp)
            df["TrainTestMembership"] = split
            frames.append(df)
    emb_df = pd.concat(frames, ignore_index=True)
    return emb_df

# T-Score mapping
def tscore_to_class(t: float, *, return_id: bool = False):
    if t > -1:
        label, idx = "Normal", 0
    elif -2.5 < t <= -1:
        label, idx = "Osteopenia", 1
    else:
        label, idx = "Osteoporosis", 2
    return idx if return_id else label


# # Data Loading

# In[9]:


labels_df = pd.read_csv(LABEL_CSV)

excluded_label_features = {
    "pat_handle", "image", "zsco_bmd_ya_L1bmd", "zsco_bmd_ya_L2bmd", 
    "zsco_bmd_ya_L3bmd", "zsco_bmd_ya_L4bmd", "AvergeT-Score", "Label"
}

# Merge based on filename/image
emb_df = load_data()
df = emb_df.merge(labels_df, left_on="filename", right_on="image", how="inner")

df["Diagnosis"] = df["AvergeT-Score"].apply(tscore_to_class)
LABEL_ENCODER = LabelEncoder()
df["DiagnosisID"] = LABEL_ENCODER.fit_transform(df["Diagnosis"])

NON_FEATURE_COLS = {
    "filename", "TrainTestMembership", "image", "AvergeT-Score",
    "Diagnosis", "DiagnosisID", "label"
} | excluded_label_features

feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
print("Remaining feature columns:", feature_cols)
print("Non-numeric columns in features:", df[feature_cols].select_dtypes(include="object").columns)

X_raw = df[feature_cols].select_dtypes(include=["number"]).values.astype("float32")

scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# Set T-score as target
y_tscore = df["AvergeT-Score"].values.astype("float32")

# Set diagnosis as second target
y_class = keras.utils.to_categorical(df["DiagnosisID"].values, num_classes=3)

# Train/test/val split
X_tr, X_te, yreg_tr, yreg_te, ycls_tr, ycls_te = train_test_split(
    X, y_tscore, y_class, test_size=0.20, random_state=42, stratify=df["DiagnosisID"]
)
val_size = int(len(X_tr) * 0.2)
X_val, X_train = X_tr[:val_size], X_tr[val_size:]
yreg_val, yreg_train = yreg_tr[:val_size], yreg_tr[val_size:]
ycls_val, ycls_train = ycls_tr[:val_size], ycls_tr[val_size:]

# Create datasets
train_data = tf.data.Dataset.from_tensor_slices(
    (X_train, {"TScore": yreg_train, "diagnosis": ycls_train})
)
train_data = train_data.shuffle(buffer_size=len(X_train), seed=42, reshuffle_each_iteration=False).batch(128)

val_data = tf.data.Dataset.from_tensor_slices(
    (X_val, {"TScore": yreg_val, "diagnosis": ycls_val})
).batch(128)


# # Model building and combined loss declaration

# In[10]:


# Diagnosis loss
ALPHA = 0.6

# T-Score loss
BETA  = 0.4

early = EarlyStopping(
    monitor="val_diagnosis_accuracy",
    patience=15,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    filepath="mlp_multi_task_learning.keras",
    monitor="val_diagnosis_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)

EMB_DIM = X.shape[1]
inputs = keras.Input(shape=(EMB_DIM,), name="embeddings")

x = keras.layers.Dense(256, activation="relu")(inputs)
x = keras.layers.Dropout(0.3)(x)
x = keras.layers.Dense(128, activation="relu")(x)

TScore_out  = keras.layers.Dense(1, name="TScore")(x)
diag_out = keras.layers.Dense(3, activation="softmax", name="diagnosis")(x)

model = keras.Model(inputs, outputs=[TScore_out, diag_out], name="mlp_multi_task_learning")

model.compile(
    optimizer=keras.optimizers.Adam(1e-4),
    loss = {"TScore": "mse", "diagnosis": "categorical_crossentropy"},
    loss_weights = {"TScore": BETA, "diagnosis": ALPHA},
    metrics = {"diagnosis": ["accuracy", keras.metrics.Recall(class_id=2, name="recall_osteoporosis")]},
)


# # Training

# In[11]:


history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=1000,
    callbacks=[early, checkpoint],
    verbose=2
)


# # Evaluation

# In[12]:


TScore_pred, diag_prob = model.predict(X_te, batch_size=256, verbose=0)
diag_pred = diag_prob.argmax(axis=1)
diag_from_reg = np.vectorize(tscore_to_class)(TScore_pred.squeeze())
y_true = ycls_te.argmax(axis=1)

rmse = np.sqrt(mean_squared_error(yreg_te, TScore_pred))
print(f"\nTest RMSE (TScore): {rmse:.3f}")

# Classification report-------------------------------------------------------------------------------------------------
print("Classification report")
print(classification_report(
        y_true,
        diag_pred,
        target_names=LABEL_ENCODER.classes_,
        digits=3))


# Confusion Matrix------------------------------------------------------------------------------------------------------
cm = confusion_matrix(y_true, diag_pred)
disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=LABEL_ENCODER.classes_)

plt.figure(figsize=(5,4))
disp.plot(cmap='Blues', values_format='d', ax=plt.gca())
plt.title('Confusion Matrix')
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.tight_layout()
plt.show()


# Roc Curve------------------------------------------------------------------------------------------------------------
fpr, tpr, roc_auc = {}, {}, {}
for i in range(3):
    fpr[i], tpr[i], _ = roc_curve(ycls_te[:, i], diag_prob[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(6,5))

for i, name in enumerate(LABEL_ENCODER.classes_):
    plt.plot(fpr[i], tpr[i],
             label=f"{name} (AUC = {roc_auc[i]:.2f})")

plt.plot([0,1], [0,1], '--', linewidth=1)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC")
plt.legend(loc="lower right", fontsize='small')
plt.tight_layout()
plt.show()

