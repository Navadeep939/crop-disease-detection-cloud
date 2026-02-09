from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import threading


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: Optional[float]


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / 'models' / 'crop_disease_model.h5'
LABELS_PATH = BASE_DIR / 'models' / 'labels.txt'

DEFAULT_LABELS = [
    'Healthy',
    'Early Blight',
    'Late Blight',
    'Leaf Spot',
    'Rust',
    'Powdery Mildew',
]

_MODEL = None
_INPUT_SIZE = None
_LABELS = None
_LOCK = threading.Lock()


def _load_labels() -> list[str]:
    if LABELS_PATH.exists():
        lines = LABELS_PATH.read_text(encoding='utf-8').splitlines()
        labels = [line.strip() for line in lines if line.strip()]
        if labels:
            return labels
    return DEFAULT_LABELS


def _infer_input_size(input_shape) -> tuple[int, int]:
    if isinstance(input_shape, (list, tuple)) and input_shape and isinstance(input_shape[0], (list, tuple)):
        input_shape = input_shape[0]

    if not isinstance(input_shape, (list, tuple)) or len(input_shape) < 3:
        return (224, 224)

    channels_last = input_shape[-1] in (1, 3, 4)
    channels_first = len(input_shape) >= 4 and input_shape[1] in (1, 3, 4)

    if channels_last:
        height, width = input_shape[-3], input_shape[-2]
    elif channels_first:
        height, width = input_shape[2], input_shape[3]
    else:
        height, width = input_shape[-3], input_shape[-2]

    if isinstance(height, int) and isinstance(width, int):
        return (width, height)

    return (224, 224)


def _get_model_and_meta():
    global _MODEL, _INPUT_SIZE, _LABELS

    if _MODEL is not None:
        return _MODEL, _INPUT_SIZE, _LABELS

    with _LOCK:
        if _MODEL is not None:
            return _MODEL, _INPUT_SIZE, _LABELS

        try:
            import tensorflow as tf  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                'TensorFlow not installed. Install it to run predictions.'
            ) from exc

        model = tf.keras.models.load_model(MODEL_PATH)
        _MODEL = model
        _INPUT_SIZE = _infer_input_size(getattr(model, 'input_shape', None))
        _LABELS = _load_labels()

    return _MODEL, _INPUT_SIZE, _LABELS


def _predict_with_tensorflow(image_bytes: bytes) -> PredictionResult:
    try:
        import io

        from PIL import Image  # type: ignore
        import numpy as np  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            'Pillow/Numpy not installed. '
            'Install them or replace this function with your model code.'
        ) from exc

    model, input_size, labels = _get_model_and_meta()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB').resize(input_size)
    array = np.array(image, dtype=np.float32) / 255.0
    array = np.expand_dims(array, axis=0)

    preds = model.predict(array)
    if isinstance(preds, (list, tuple)):
        preds = preds[0]
    if hasattr(preds, 'ndim') and preds.ndim == 2:
        preds = preds[0]
    idx = int(np.argmax(preds))
    confidence = float(preds[idx]) if idx < len(preds) else None
    if labels and idx < len(labels):
        label = labels[idx]
    else:
        label = f'Class {idx}'
    return PredictionResult(label=label, confidence=confidence)


def predict_disease(image_bytes: bytes) -> Tuple[str, Optional[float]]:
    """
    Returns (label, confidence). Falls back to a placeholder if model is missing.
    """
    if not MODEL_PATH.exists():
        return ('Model not configured', None)

    result = _predict_with_tensorflow(image_bytes)
    return result.label, result.confidence
