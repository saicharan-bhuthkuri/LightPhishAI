
# LightPhishAI (Reference Implementation)

Lightweight, multimodal phishing detection for IoT/edge. This reference code implements:
- URL char-level encoder (TinyText surrogate for TinyBERT)
- Lightweight CNN for webpage screenshots
- MLP for metadata
- Adaptive attention fusion
- Binary classifier
- Training / inference loops
- ONNX export

## Quickstart (demo)
```bash
python main_demo.py
```

This trains a tiny model for a couple of epochs on synthetic data in `data/toy_data.csv` and saves a checkpoint `lightphishai_demo.pt`.

## Train on your dataset
Prepare a CSV with columns:
```
url,image_path,domain_age,ssl_valid,whois_count,label
```
Then run:
```bash
python -m lightphishai.train --csv /path/to/your.csv --epochs 10 --batch_size 32 --lr 1e-3 --save model.pt
```

## Inference
```python
from lightphishai.infer import load_model, predict
model, tok, device = load_model("model.pt")
label, prob, weights = predict(model, tok, url, image_path, [domain_age, ssl_valid, whois_count], device)
print(label, prob, weights)  # weights = attention over [text, image, metadata]
```

## ONNX Export
```python
from lightphishai.export_onnx import export_to_onnx
export_to_onnx("model.pt", "lightphishai.onnx")
```

## Notes
- This is a **reference** implementation designed to be runnable offline. It uses a tiny BiGRU encoder in place of a pretrained TinyBERT to avoid external downloads. To swap in a real TinyBERT, replace `TextEncoderTiny` with a `transformers`-based module.
- Image encoder is a lightweight CNN for speed. You can replace it with MobileNetV2 if torchvision weights are available.
