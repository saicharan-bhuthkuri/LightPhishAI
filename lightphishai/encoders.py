
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class TextEncoderTiny(nn.Module):
    """
    Lightweight URL encoder: char-embedding + BiGRU -> pooled representation.
    """
    def __init__(self, vocab_size: int, emb_dim: int = 64, hidden: int = 64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.gru = nn.GRU(input_size=emb_dim, hidden_size=hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.out_dim = hidden * 2

    def forward(self, x):  # x: [B, L]
        emb = self.emb(x)            # [B,L,E]
        out, h = self.gru(emb)       # out: [B,L,2H]
        # mean-pool over sequence length (mask ignored for simplicity)
        feat = out.mean(dim=1)       # [B,2H]
        return feat

class ImageEncoderLite(nn.Module):
    """
    Lightweight CNN for 224x224 RGB images -> 128-D vector.
    """
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.proj = nn.Linear(128, out_dim)
        self.out_dim = out_dim

    def forward(self, x):  # x: [B,3,224,224]
        h = self.net(x)           # [B,128,1,1]
        h = h.view(h.size(0), -1) # [B,128]
        return self.proj(h)       # [B,out_dim]

class MetadataEncoderMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, out_dim: int = 64, dropout: float = 0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim), nn.ReLU(inplace=True)
        )
        self.out_dim = out_dim

    def forward(self, x):  # x: [B, in_dim]
        return self.mlp(x) # [B, out_dim]

class AttentionFusion(nn.Module):
    """
    Adaptive attention over modality vectors.
    Inputs: t (B,Dt), i (B,Di), m (B,Dm). Projects to common D, scores -> softmax -> weighted sum.
    """
    def __init__(self, d_t: int, d_i: int, d_m: int, d_common: int = 128):
        super().__init__()
        self.pt = nn.Linear(d_t, d_common)
        self.pi = nn.Linear(d_i, d_common)
        self.pm = nn.Linear(d_m, d_common)
        self.scorer = nn.Linear(d_common*3, 3)
        self.out_dim = d_common

    def forward(self, t, i, m):
        t_ = self.pt(t)  # [B,D]
        i_ = self.pi(i)
        m_ = self.pm(m)
        concat = torch.cat([t_, i_, m_], dim=1)  # [B,3D]
        alpha = self.scorer(concat)              # [B,3]
        w = torch.softmax(alpha, dim=1)          # [B,3]
        # Weighted sum of modality embeddings
        fused = w[:,0:1]*t_ + w[:,1:2]*i_ + w[:,2:3]*m_  # [B,D]
        return fused, w

class ClassifierHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h = self.drop(h)
        logits = self.fc2(h)
        return logits  # use BCEWithLogitsLoss
