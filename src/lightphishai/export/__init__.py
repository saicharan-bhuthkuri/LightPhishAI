"""ONNX export and verification utilities."""

__all__ = ["export_to_onnx", "verify_onnx"]

_EXPORTS = {
    "export_to_onnx": ("lightphishai.export.export_onnx", "export_to_onnx"),
    "verify_onnx": ("lightphishai.export.verify", "verify_onnx"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = __import__(module_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
