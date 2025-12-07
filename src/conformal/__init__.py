"""Conformal prediction module for uncertainty quantification in text-to-SQL."""

# Lazy imports to avoid circular dependencies
def __getattr__(name):
    if name == "NegativeExampleGenerator":
        from src.conformal.negative_templates import NegativeExampleGenerator
        return NegativeExampleGenerator
    elif name == "ConformalDatasetGenerator":
        from src.conformal.dataset_generator import ConformalDatasetGenerator
        return ConformalDatasetGenerator
    elif name == "ConformalClassifier":
        from src.conformal.classifier import ConformalClassifier
        return ConformalClassifier
    elif name == "ConformalCalibrator":
        from src.conformal.calibrator import ConformalCalibrator
        return ConformalCalibrator
    elif name == "ConformalAgenticPipeline":
        from src.conformal.pipeline_integration import ConformalAgenticPipeline
        return ConformalAgenticPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "NegativeExampleGenerator",
    "ConformalDatasetGenerator",
    "ConformalClassifier",
    "ConformalCalibrator",
    "ConformalAgenticPipeline",
]
