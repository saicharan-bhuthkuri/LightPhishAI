
import torch
from tokenizer import CharTokenizer
from model import LightPhishAI
from dataset import load_image, MinMaxScaler
import numpy as np

def load_model(ckpt_path: str, device: str = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    vocab = ckpt["vocab"]
    meta_in_dim = ckpt["meta_in_dim"]
    model = LightPhishAI(vocab_size=len(vocab), meta_in_dim=meta_in_dim).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = CharTokenizer(vocab=vocab, max_len=96)
    return model, tok, device

def predict(model, tok, url: str, image_path: str, metadata_vec, device: str):
    url_ids = torch.tensor([tok.encode(url)], dtype=torch.long).to(device)
    img = load_image(image_path).unsqueeze(0).to(device)
    meta = torch.tensor([metadata_vec], dtype=torch.float32).to(device)
    with torch.no_grad():
        logits, w = model(url_ids, img, meta)
        prob = torch.sigmoid(logits).item()
        label = 1 if prob >= 0.5 else 0
        weights = w.squeeze(0).cpu().numpy().tolist()
    return label, prob, weights
