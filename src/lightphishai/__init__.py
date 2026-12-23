"""LightPhishAI: lightweight multimodal phishing detection reference implementation."""

__version__ = "0.4.0"

__all__ = [
    "CharTokenizer",
    "LightPhishAI",
    "MinMaxScaler",
    "PhishDataset",
    "PhishFusionNet",
    "benchmark_model",
    "export_to_onnx",
    "generate_eda_report",
    "load_model",
    "predict",
    "predict_batch",
    "run_explainability",
    "train",
    "verify_onnx",
]

_EXPORTS = {
    "CharTokenizer": ("lightphishai.data.tokenizer", "CharTokenizer"),
    "MinMaxScaler": ("lightphishai.data.dataset", "MinMaxScaler"),
    "PhishDataset": ("lightphishai.data.dataset", "PhishDataset"),
    "LightPhishAI": ("lightphishai.models.network", "LightPhishAI"),
    "PhishFusionNet": ("lightphishai.models.network", "PhishFusionNet"),
    "train": ("lightphishai.training.train", "train"),
    "load_model": ("lightphishai.inference.infer", "load_model"),
    "predict": ("lightphishai.inference.infer", "predict"),
    "predict_batch": ("lightphishai.inference.infer", "predict_batch"),
    "benchmark_model": ("lightphishai.inference.benchmark", "benchmark_model"),
    "export_to_onnx": ("lightphishai.export.export_onnx", "export_to_onnx"),
    "verify_onnx": ("lightphishai.export.verify", "verify_onnx"),
    "generate_eda_report": ("lightphishai.analysis.eda_report", "generate_eda_report"),
    "run_explainability": ("lightphishai.analysis.explain_shap_lime", "run_explainability"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = __import__(module_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
