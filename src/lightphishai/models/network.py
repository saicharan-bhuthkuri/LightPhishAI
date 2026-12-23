from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from lightphishai.models.encoders import (
    AttentionFusion,
    ClassifierHead,
    ImageEncoderLite,
    MetadataEncoderMLP,
    TextEncoderTiny,
)

if TYPE_CHECKING:
    from lightphishai.data.dataset import MinMaxScaler

ARCH_VERSION = "v2"


class PhishFusionNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        meta_in_dim: int,
        url_max_len: int = 96,
        dropout: float = 0.2,
        fusion_temp: float = 1.5,
        modality_dropout: float = 0.0,
    ):
        super().__init__()
        self.url_max_len = url_max_len
        self.text_enc = TextEncoderTiny(
            vocab_size=vocab_size, emb_dim=64, hidden=64, dropout=dropout * 0.5
        )  # -> 128
        self.image_enc = ImageEncoderLite(out_dim=128)  # -> 128
        self.meta_enc = MetadataEncoderMLP(
            in_dim=meta_in_dim, hidden=64, out_dim=64, dropout=dropout * 0.5
        )  # -> 64

        self.fusion = AttentionFusion(
            d_t=self.text_enc.out_dim,
            d_i=self.image_enc.out_dim,
            d_m=self.meta_enc.out_dim,
            d_common=128,
            temperature=fusion_temp,
            modality_dropout=modality_dropout,
        )
        self.cls = ClassifierHead(in_dim=self.fusion.out_dim, hidden=64, dropout=dropout)

    def forward(
        self,
        url_ids: torch.Tensor,
        image: torch.Tensor,
        metadata: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t = self.text_enc(url_ids)  # [B, 128]
        i = self.image_enc(image)  # [B, 128]
        m = self.meta_enc(metadata)  # [B, 64]
        fused, w = self.fusion(t, i, m)  # [B, 128], [B, 3]
        logits = self.cls(fused)  # [B, 1]
        return logits, w


class LightPhishAI(nn.Module):
    """
    Wrapper exposing signature: (url_ids, image, metadata) -> (logits, fusion_weights).
    """

    meta_scaler: Optional["MinMaxScaler"]
    meta_cols: Optional[List[str]]
    model_config: Dict[str, Union[int, float, str]]

    def __init__(
        self,
        vocab_size: int,
        meta_in_dim: int,
        url_max_len: int = 96,
        dropout: float = 0.2,
        fusion_temp: float = 1.5,
        modality_dropout: float = 0.0,
    ):
        super().__init__()
        self.core = PhishFusionNet(
            vocab_size=vocab_size,
            meta_in_dim=meta_in_dim,
            url_max_len=url_max_len,
            dropout=dropout,
            fusion_temp=fusion_temp,
            modality_dropout=modality_dropout,
        )
        self.model_config = {
            "arch_version": ARCH_VERSION,
            "dropout": dropout,
            "fusion_temp": fusion_temp,
            "modality_dropout": modality_dropout,
        }
        self.meta_scaler = None
        self.meta_cols = None

    def forward(
        self,
        url_ids: torch.Tensor,
        image: torch.Tensor,
        metadata: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.core(url_ids, image, metadata)
