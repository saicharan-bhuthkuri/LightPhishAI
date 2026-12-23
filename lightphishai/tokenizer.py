import re
from typing import List, Dict

class CharTokenizer:
    """
    Simple character-level tokenizer for URLs.
    Builds a vocabulary from provided URLs; unknown chars map to <unk>.
    """
    def __init__(self, vocab: Dict[str,int]=None, max_len: int=96):
        self.specials = ['<pad>', '<unk>']
        self.max_len = max_len
        self.vocab = vocab or {}
        if not vocab:
            for i, tok in enumerate(self.specials):
                self.vocab[tok] = i

    def fit(self, urls: List[str]):
        idx = len(self.vocab)
        allowed = set("abcdefghijklmnopqrstuvwxyz0123456789:/._-?&=%#@~+")
        for url in urls:
            for ch in url.lower():
                if ch not in allowed:
                    # map other characters to underscore to reduce noise
                    ch = '_'
                if ch not in self.vocab:
                    self.vocab[ch] = idx
                    idx += 1

    def encode(self, url: str):
        allowed = set("abcdefghijklmnopqrstuvwxyz0123456789:/._-?&=%#@~+")
        ids = []
        for ch in url.lower():
            if ch not in allowed:
                ch = '_'
            ids.append(self.vocab.get(ch, self.vocab['<unk>']))
        # pad / truncate
        if len(ids) < self.max_len:
            ids = ids + [self.vocab['<pad>']] * (self.max_len - len(ids))
        else:
            ids = ids[:self.max_len]
        return ids

    @property
    def pad_id(self) -> int:
        return self.vocab['<pad>']
