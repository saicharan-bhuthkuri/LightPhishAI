"""Dataset EDA and model explainability tools."""

__all__ = ["generate_eda_report", "run_explainability"]

_EXPORTS = {
    "generate_eda_report": ("lightphishai.analysis.eda_report", "generate_eda_report"),
    "run_explainability": ("lightphishai.analysis.explain_shap_lime", "run_explainability"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = __import__(module_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
