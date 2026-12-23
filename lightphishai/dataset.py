import os, csv, math, random
from typing import List, Dict, Tuple
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             roc_curve, auc, precision_recall_curve, accuracy_score,
                             f1_score, precision_score, recall_score)
from lightphishai.tokenizer import CharTokenizer


# -------------------- Paths --------------------
CSV_PATH = "C:/Users/avula/slk projects/Mrs. Gaddam Lakshmi/LightPhishAI/data/toy_data.csv"
IMAGE_PATH = "C:/Users/avula/slk projects/Mrs. Gaddam Lakshmi/LightPhishAI/data/images"

# -------------------- Utilities --------------------
def load_image(path, size=(224,224)):
    full_path = os.path.join(IMAGE_PATH, path)
    if not os.path.exists(full_path):
        img = Image.new("RGB", size, (0,0,0))
    else:
        img = Image.open(full_path).convert("RGB").resize(size)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.transpose(arr, (2,0,1))  # CHW
    return torch.from_numpy(arr)

class MinMaxScaler:
    def __init__(self):
        self.mins = None
        self.maxs = None

    def fit(self, X: np.ndarray):
        self.mins = X.min(axis=0)
        self.maxs = X.max(axis=0)
        self.maxs = np.where(self.maxs - self.mins == 0, self.mins + 1.0, self.maxs)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mins) / (self.maxs - self.mins)

# -------------------- Dataset --------------------
class PhishDataset(Dataset):
    def __init__(self, csv_path: str, tokenizer: CharTokenizer, scaler: MinMaxScaler=None):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.scaler = scaler

        meta_cols = ['domain_age','ssl_valid','whois_count']
        self.meta = self.df[meta_cols].astype("float32").values
        if self.scaler is None:
            self.scaler = MinMaxScaler()
            self.scaler.fit(self.meta)
        self.meta = self.scaler.transform(self.meta).astype("float32")

        self.labels = self.df['label'].astype("float32").values
        if len(self.tokenizer.vocab) <= 2:
            self.tokenizer.fit(self.df['url'].tolist())
        self.meta_in_dim = self.meta.shape[1]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        url_ids = self.tokenizer.encode(row['url'])
        img = load_image(row['image_path'])
        meta_vec = self.meta[idx]
        y = self.labels[idx]
        return (
            torch.tensor(url_ids, dtype=torch.long),
            torch.tensor(img, dtype=torch.float32),
            torch.tensor(meta_vec, dtype=torch.float32),
            torch.tensor([y], dtype=torch.float32),
            row['url'],          # store URL for analysis
            row['image_path']    # store image path for visualization
        )

# -------------------- Model --------------------
class URLEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
    def forward(self, x):
        x = self.embed(x)
        out, _ = self.rnn(x)
        return out[:,-1,:]

class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3, stride=1, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,stride=1,padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1)
        )
    def forward(self, x):
        x = self.cnn(x)
        return x.view(x.size(0), -1)

class MetadataEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    def forward(self, x):
        return self.mlp(x)

class PhishNet(nn.Module):
    def __init__(self, vocab_size, meta_dim):
        super().__init__()
        self.url_enc = URLEncoder(vocab_size)
        self.img_enc = ImageEncoder()
        self.meta_enc = MetadataEncoder(meta_dim)
        self.classifier = nn.Sequential(
            nn.Linear(64*2 + 64 + 16, 64),
            nn.ReLU(),
            nn.Linear(64,1),
            nn.Sigmoid()
        )
    def forward(self, url, img, meta):
        u = self.url_enc(url)
        i = self.img_enc(img)
        m = self.meta_enc(meta)
        x = torch.cat([u,i,m], dim=1)
        return self.classifier(x)

# -------------------- Collate --------------------
def collate_fn(batch):
    urls, imgs, metas, labels, urls_text, imgs_path = zip(*batch)
    urls = nn.utils.rnn.pad_sequence(urls, batch_first=True)
    imgs = torch.stack(imgs)
    metas = torch.stack(metas)
    labels = torch.stack(labels)
    return urls, imgs, metas, labels, urls_text, imgs_path

# -------------------- Prepare Data --------------------
tokenizer = CharTokenizer()
dataset = PhishDataset(CSV_PATH, tokenizer)
train_size = int(0.8*len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)

# -------------------- Model --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PhishNet(len(tokenizer.vocab), dataset.meta_in_dim).to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# -------------------- Training --------------------
for epoch in range(30):
    model.train()
    running_loss = 0
    for urls, imgs, metas, labels, _, _ in train_loader:
        urls, imgs, metas, labels = urls.to(device), imgs.to(device), metas.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(urls, imgs, metas)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch+1}/30, Loss: {running_loss/len(train_loader):.4f}")

# -------------------- Evaluation --------------------
model.eval()
all_labels, all_preds, all_probs = [], [], []
urls_text_list, imgs_path_list = [], []

with torch.no_grad():
    for urls, imgs, metas, labels, urls_text, imgs_path in val_loader:
        urls, imgs, metas = urls.to(device), imgs.to(device), metas.to(device)
        outputs = model(urls, imgs, metas)
        all_probs.extend(outputs.cpu().numpy())
        all_preds.extend((outputs.cpu().numpy() > 0.5).astype(int))
        all_labels.extend(labels.cpu().numpy())
        urls_text_list.extend(urls_text)
        imgs_path_list.extend(imgs_path)

all_labels = np.array(all_labels).flatten()
all_preds = np.array(all_preds).flatten()
all_probs = np.array(all_probs).flatten()

# -------------------- Metrics --------------------
acc = accuracy_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)
prec = precision_score(all_labels, all_preds)
rec = recall_score(all_labels, all_preds)
print(f"Accuracy: {acc:.4f}, F1 Score: {f1:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}")

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(all_labels, all_probs)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, color='darkorange', label=f'ROC curve (AUC={roc_auc:.2f})')
plt.plot([0,1],[0,1], linestyle='--')
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve")
plt.legend()
plt.show()

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(all_labels, all_probs)
plt.figure(figsize=(6,4))
plt.plot(recall, precision, color='purple')
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.show()

# Predicted Probability Histogram
plt.figure(figsize=(6,4))
sns.histplot(all_probs, bins=30, kde=True, color='skyblue')
plt.title("Histogram of Predicted Probabilities")
plt.xlabel("Predicted Probability")
plt.ylabel("Count")
plt.show()

# Predicted vs Actual scatter
plt.figure(figsize=(6,4))
sns.scatterplot(x=all_probs, y=all_labels + np.random.uniform(-0.05,0.05,len(all_labels)), alpha=0.6)
plt.xlabel("Predicted Probability")
plt.ylabel("Actual Label (with jitter)")
plt.title("Predicted Probability vs Actual Label")
plt.show()

# Feature correlation with predicted probability
df_val = dataset.df.iloc[val_ds.indices].copy()
df_val['pred_prob'] = all_probs
df_val['url_length'] = df_val['url'].apply(len)
meta_cols = ['domain_age','ssl_valid','whois_count','url_length']

plt.figure(figsize=(8,6))
sns.heatmap(df_val[meta_cols + ['pred_prob']].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation: Metadata & URL Length vs Predicted Probability")
plt.show()

# Top-5 confident phishing URLs with images
topk = 5
df_val_sorted = df_val.sort_values('pred_prob', ascending=False)
print("Top 5 predicted phishing URLs:")
print(df_val_sorted[['url','pred_prob','label']].head(topk))

plt.figure(figsize=(15,4))
for i, (_, row) in enumerate(df_val_sorted.head(topk).iterrows()):
    img_path = os.path.join(IMAGE_PATH, row['image_path'])
    if os.path.exists(img_path):
        img = Image.open(img_path).convert("RGB").resize((128,128))
    else:
        img = Image.new("RGB",(128,128),(0,0,0))
    plt.subplot(1,topk,i+1)
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"{row['url']}\nProb:{row['pred_prob']:.2f}")
plt.suptitle("Top-5 Predicted Phishing URLs with Images")
plt.show()
