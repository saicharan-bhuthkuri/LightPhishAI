import os
import warnings
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from lightphishai.data.tokenizer import CharTokenizer
from lightphishai.utils.paths import DEFAULT_CSV_PATH, DEFAULT_IMAGE_DIR, PROJECT_ROOT

CSV_PATH = DEFAULT_CSV_PATH
IMAGE_PATH = DEFAULT_IMAGE_DIR
DEFAULT_META_COLS: Tuple[str, ...] = ("domain_age", "ssl_valid", "whois_count")


def resolve_image_path(path: str, image_dir: str = IMAGE_PATH) -> str:
    """Resolve an image path across cwd, repo root, image_dir, or legacy basename."""
    candidates = [
        path,
        str(PROJECT_ROOT / path),
        os.path.join(image_dir, path),
        os.path.join(image_dir, os.path.basename(path)),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]


def load_image(
    path: str,
    size: Tuple[int, int] = (224, 224),
    image_dir: str = IMAGE_PATH,
    warn_missing: bool = True,
) -> torch.Tensor:
    full_path = resolve_image_path(path, image_dir=image_dir)
    if not os.path.exists(full_path):
        if warn_missing:
            warnings.warn(
                f"Image not found at '{path}' (resolved: '{full_path}'); using black placeholder.",
                RuntimeWarning,
                stacklevel=2,
            )
        img = Image.new("RGB", size, (0, 0, 0))
    else:
        with Image.open(full_path) as opened:
            img = opened.convert("RGB").resize(size)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    return torch.from_numpy(arr.copy())


class MinMaxScaler:
    def __init__(
        self,
        mins: Optional[np.ndarray] = None,
        maxs: Optional[np.ndarray] = None,
    ):
        self.mins: Optional[np.ndarray] = (
            None if mins is None else np.asarray(mins, dtype=np.float32)
        )
        self.maxs: Optional[np.ndarray] = (
            None if maxs is None else np.asarray(maxs, dtype=np.float32)
        )

    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        arr = np.asarray(X, dtype=np.float32)
        mins = arr.min(axis=0)
        maxs = arr.max(axis=0)
        self.mins = mins.astype(np.float32)
        self.maxs = np.where(maxs - mins == 0, mins + 1.0, maxs).astype(np.float32)
        return self

    def transform(
        self,
        X: Union[Sequence[float], np.ndarray],
        clip_range: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        if self.mins is None or self.maxs is None:
            raise ValueError("MinMaxScaler must be fitted or loaded before calling transform().")
        arr = np.asarray(X, dtype=np.float32)
        scaled = ((arr - self.mins) / (self.maxs - self.mins)).astype(np.float32)
        if clip_range is not None:
            scaled = np.clip(scaled, clip_range[0], clip_range[1]).astype(np.float32)
        return scaled

    def to_dict(self) -> Dict[str, List[float]]:
        if self.mins is None or self.maxs is None:
            raise ValueError("MinMaxScaler has not been fitted yet.")
        return {
            "mins": self.mins.astype(float).tolist(),
            "maxs": self.maxs.astype(float).tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Sequence[float]]) -> "MinMaxScaler":
        return cls(
            mins=np.asarray(data["mins"], dtype=np.float32),
            maxs=np.asarray(data["maxs"], dtype=np.float32),
        )


class PhishDataset(Dataset):
    def __init__(
        self,
        csv_path: Optional[str] = None,
        tokenizer: Optional[CharTokenizer] = None,
        scaler: Optional[MinMaxScaler] = None,
        df: Optional[pd.DataFrame] = None,
        meta_cols: Sequence[str] = DEFAULT_META_COLS,
        image_dir: str = IMAGE_PATH,
        fit_tokenizer: bool = True,
    ):
        if df is not None:
            self.df = df.reset_index(drop=True).copy()
        elif csv_path is not None:
            self.df = pd.read_csv(csv_path)
        else:
            raise ValueError("Provide either csv_path or df to PhishDataset.")

        self.meta_cols: List[str] = list(meta_cols)
        required = {"url", "image_path", "label", *self.meta_cols}
        missing = sorted(required - set(self.df.columns))
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")

        if self.df[self.meta_cols + ["label"]].isna().any().any():
            raise ValueError("Dataset contains NaN values in metadata or label columns.")

        self.image_dir = image_dir
        self.tokenizer = tokenizer if tokenizer is not None else CharTokenizer()

        raw_meta = self.df[self.meta_cols].astype("float32").values
        if scaler is None:
            self.scaler = MinMaxScaler().fit(raw_meta)
        else:
            self.scaler = scaler
        self.meta = self.scaler.transform(raw_meta)

        self.labels = self.df["label"].astype("float32").values
        if fit_tokenizer and len(self.tokenizer.vocab) <= 2:
            self.tokenizer.fit(self.df["url"].astype(str).tolist())
        self.meta_in_dim = self.meta.shape[1]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        url_ids = self.tokenizer.encode(str(row["url"]))
        img = load_image(str(row["image_path"]), image_dir=self.image_dir)
        meta_vec = self.meta[index]
        y = self.labels[index]
        return (
            torch.tensor(url_ids, dtype=torch.long),
            img,
            torch.from_numpy(meta_vec.copy()),
            torch.tensor([y], dtype=torch.float32),
            str(row["url"]),
            str(row["image_path"]),
        )
