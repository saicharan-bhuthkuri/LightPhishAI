from typing import Dict, List, Optional


class CharTokenizer:
    """
    Simple character-level tokenizer for URLs.
    Builds a vocabulary from provided URLs; unknown chars map to <unk>.
    """

    ALLOWED_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789:/._-?&=%#@~+")

    def __init__(self, vocab: Optional[Dict[str, int]] = None, max_len: int = 96):
        self.specials = ["<pad>", "<unk>"]
        self.max_len = max_len
        if vocab is not None:
            self.vocab: Dict[str, int] = dict(vocab)
        else:
            self.vocab = {tok: i for i, tok in enumerate(self.specials)}

    def fit(self, urls: List[str]) -> None:
        idx = len(self.vocab)
        for url in urls:
            for ch in url.lower():
                if ch not in self.ALLOWED_CHARS:
                    ch = "_"
                if ch not in self.vocab:
                    self.vocab[ch] = idx
                    idx += 1

    def encode(self, url: str) -> List[int]:
        unk_id = self.vocab["<unk>"]
        pad_id = self.vocab["<pad>"]
        ids = [
            self.vocab.get(ch if ch in self.ALLOWED_CHARS else "_", unk_id)
            for ch in url.lower()
        ]
        if len(ids) < self.max_len:
            ids.extend([pad_id] * (self.max_len - len(ids)))
        else:
            ids = ids[: self.max_len]
        return ids

    @property
    def pad_id(self) -> int:
        return self.vocab["<pad>"]
