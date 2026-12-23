"""Inference and benchmarking helpers."""

__all__ = ["benchmark_model", "load_model", "predict", "predict_batch"]

_EXPORTS = {
    "benchmark_model": ("lightphishai.inference.benchmark", "benchmark_model"),
    "load_model": ("lightphishai.inference.infer", "load_model"),
    "predict": ("lightphishai.inference.infer", "predict"),
    "predict_batch": ("lightphishai.inference.infer", "predict_batch"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = __import__(module_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
