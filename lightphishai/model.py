
from typing import Dict, Tuple
import torch
import torch.nn as nn
from lightphishai.encoders import (
    TextEncoderTiny,
    ImageEncoderLite,
    MetadataEncoderMLP,
    AttentionFusion,
    ClassifierHead
)



class PhishFusionNet(nn.Module):
    def __init__(self, vocab_size: int, meta_in_dim: int, url_max_len: int = 96):
        super().__init__()
        # Encoders
        self.text_enc = TextEncoderTiny(vocab_size=vocab_size, emb_dim=64, hidden=64)   # -> 128
        self.image_enc = ImageEncoderLite(out_dim=128)                                  # -> 128
        self.meta_enc = MetadataEncoderMLP(in_dim=meta_in_dim, hidden=64, out_dim=64)   # -> 64

        # Fusion + classifier
        self.fusion = AttentionFusion(d_t=self.text_enc.out_dim, d_i=self.image_enc.out_dim, d_m=self.meta_enc.out_dim, d_common=128)
        self.cls = ClassifierHead(in_dim=self.fusion.out_dim, hidden=64, dropout=0.2)

    def forward(self, url_ids, image, metadata):
        t = self.text_enc(url_ids)          # [B,128]
        i = self.image_enc(image)           # [B,128]
        m = self.meta_enc(metadata)         # [B,64]
        fused, w = self.fusion(t, i, m)     # [B,128], [B,3]
        logits = self.cls(fused)            # [B,1]
        return logits, w

class LightPhishAI(nn.Module):
    """
    Wrapper to expose the full pipeline signature: (url_ids, image, metadata) -> logits
    """
    def __init__(self, vocab_size: int, meta_in_dim: int):
        super().__init__()
        self.core = PhishFusionNet(vocab_size=vocab_size, meta_in_dim=meta_in_dim)

    def forward(self, url_ids, image, metadata):
        logits, w = self.core(url_ids, image, metadata)
        return logits, w
