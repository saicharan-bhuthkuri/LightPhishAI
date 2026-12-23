import torch
import torch.nn as nn


class DSConvBlock(nn.Module):
    """
    Depthwise-separable convolution block (MobileNetV2-inspired) with optional residual skip.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            # Depthwise spatial conv
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.GroupNorm(8, in_ch, eps=1e-4),
            nn.ReLU6(inplace=True),
            # Pointwise channel mixing
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.GroupNorm(8, out_ch, eps=1e-4),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class SEBlock(nn.Module):
    """
    Lightweight Squeeze-and-Excitation channel attention block.
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class TextEncoderTiny(nn.Module):
    """
    Lightweight URL encoder: char-embedding + masked Conv1d n-gram stem + BiGRU
    + masked mean/max pooling projected to 128-D with LayerNorm.
    """

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 64,
        hidden: int = 64,
        pad_idx: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.conv_stem = nn.Conv1d(emb_dim, emb_dim, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Linear(hidden * 4, hidden * 2)
        self.norm = nn.LayerNorm(hidden * 2)
        self.drop = nn.Dropout(dropout)
        self.out_dim = hidden * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, L]
        mask = (x != self.pad_idx).unsqueeze(-1)  # [B, L, 1]
        emb = self.emb(x)  # [B, L, E]
        mask_f = mask.to(emb.dtype)
        emb = emb * mask_f

        # Residual local character n-gram mixing (masked so pad stays zero).
        conv_out = self.act(self.conv_stem(emb.transpose(1, 2)).transpose(1, 2))
        seq = (emb + conv_out) * mask_f

        out, _ = self.gru(seq)  # [B, L, 2H]

        # Masked mean pooling + masked max pooling to capture both global & sharp cues.
        lengths = mask_f.sum(dim=1).clamp(min=1.0)  # [B, 1]
        mean_pool = (out * mask_f).sum(dim=1) / lengths  # [B, 2H]

        has_tokens = (mask_f.sum(dim=1) > 0).to(out.dtype)  # [B, 1]
        neg_fill = -1e4 if out.dtype == torch.float16 else -1e9
        masked_out = out.masked_fill(~mask, neg_fill)
        max_pool = masked_out.max(dim=1).values * has_tokens  # [B, 2H]

        pooled = torch.cat([mean_pool, max_pool], dim=1)  # [B, 4H]
        feat = self.norm(self.drop(self.proj(pooled)))
        return feat * has_tokens


class ImageEncoderLite(nn.Module):
    """
    Compact depthwise-separable CNN with Squeeze-and-Excitation for 224x224 RGB images.
    """

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 24, eps=1e-4),
            nn.ReLU6(inplace=True),
            DSConvBlock(24, 32, stride=2),
            DSConvBlock(32, 64, stride=2),
            DSConvBlock(64, 96, stride=2),
            DSConvBlock(96, 128, stride=2),
            DSConvBlock(128, 128, stride=1),
            SEBlock(128, reduction=4),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, 3, 224, 224]
        h = self.net(x).view(x.size(0), -1)  # [B, 128]
        return self.norm(self.proj(h))  # [B, out_dim]


class MetadataEncoderMLP(nn.Module):
    """
    Residual LayerNorm MLP for tabular domain/SSL/WHOIS metadata.
    """

    def __init__(self, in_dim: int, hidden: int = 64, out_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.ff = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(hidden, out_dim) if hidden != out_dim else nn.Identity()
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, in_dim]
        # Bound extreme unclipped values so LayerNorm variance cannot overflow FP32/FP16.
        bound = 100.0 if x.dtype == torch.float16 else 1e6
        x_safe = torch.clamp(x, min=-bound, max=bound)
        h = self.in_proj(x_safe)
        h = h + self.ff(h)
        return self.out_proj(h)


class AttentionFusion(nn.Module):
    """
    LayerNorm-balanced, temperature-scaled adaptive attention fusion with optional
    training-time modality dropout to mitigate greedy modality collapse.
    """

    def __init__(
        self,
        d_t: int,
        d_i: int,
        d_m: int,
        d_common: int = 128,
        temperature: float = 1.5,
        modality_dropout: float = 0.0,
    ):
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        self.temperature = temperature
        self.modality_dropout = modality_dropout
        self.pt = nn.Sequential(nn.Linear(d_t, d_common), nn.LayerNorm(d_common))
        self.pi = nn.Sequential(nn.Linear(d_i, d_common), nn.LayerNorm(d_common))
        self.pm = nn.Sequential(nn.Linear(d_m, d_common), nn.LayerNorm(d_common))
        self.scorer = nn.Sequential(
            nn.Linear(d_common * 3, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        self.out_dim = d_common

    def forward(
        self,
        t: torch.Tensor,
        i: torch.Tensor,
        m: torch.Tensor,
    ):
        t_ = self.pt(t)  # [B, D]
        i_ = self.pi(i)
        m_ = self.pm(m)

        if self.training and self.modality_dropout > 0.0:
            keep = torch.rand(3, device=t_.device) >= self.modality_dropout
            if not bool(keep.any().item()):
                keep[int(torch.randint(0, 3, (1,), device=t_.device).item())] = True
            t_ = t_ * keep[0].to(t_.dtype)
            i_ = i_ * keep[1].to(i_.dtype)
            m_ = m_ * keep[2].to(m_.dtype)

        concat = torch.cat([t_, i_, m_], dim=1)  # [B, 3D]
        alpha = self.scorer(concat) / self.temperature  # [B, 3]
        # Compute softmax in FP32 to prevent FP16/BF16 overflow and underflow.
        w = torch.softmax(alpha.float(), dim=1).to(alpha.dtype)  # [B, 3]
        fused = w[:, 0:1] * t_ + w[:, 1:2] * i_ + w[:, 2:3] * m_  # [B, D]
        return fused, w


class ClassifierHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # use BCEWithLogitsLoss
