"""Training pipeline for LightPhishAI."""

__all__ = ["EvalMetrics", "set_seed", "train"]

_EXPORTS = {
    "EvalMetrics": ("lightphishai.training.train", "EvalMetrics"),
    "set_seed": ("lightphishai.training.train", "set_seed"),
    "train": ("lightphishai.training.train", "train"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = __import__(module_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
