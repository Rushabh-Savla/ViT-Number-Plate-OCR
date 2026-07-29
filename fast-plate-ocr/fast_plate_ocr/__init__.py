"""
fast-plate-ocr package.
"""

from fast_plate_ocr.core.types import PlatePrediction

try:
    from fast_plate_ocr.inference.plate_recognizer import LicensePlateRecognizer
except ModuleNotFoundError:
    # ONNX Runtime is optional for training workflows.
    LicensePlateRecognizer = None

__all__ = ["LicensePlateRecognizer", "PlatePrediction"]