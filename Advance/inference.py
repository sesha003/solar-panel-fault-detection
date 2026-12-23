"""Shared image preprocessing and model loading.

Both the training notebook and the Streamlit app import from here, so an image
is resized and converted exactly the same way at training time and at
inference time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np
from PIL import Image, ImageOps

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
MODEL_FILENAME = "solar_panel_vgg16.keras"
CLASS_NAMES_FILENAME = "class_names.json"
MODEL_INFO_FILENAME = "model_info.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
RESAMPLE = Image.Resampling.BILINEAR


def load_pil_image(source: str | Path | BinaryIO) -> Image.Image:
    """Open an image, apply its EXIF rotation and convert it to RGB."""
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_to_array(image: Image.Image, image_size: tuple[int, int]) -> np.ndarray:
    """Resize to (height, width) and return raw 0-255 pixels as uint8.

    VGG16's own `preprocess_input` is baked into the model, so no scaling here.
    """
    height, width = image_size
    resized = image.resize((width, height), RESAMPLE)
    return np.asarray(resized, dtype=np.uint8)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _looks_like_probabilities(values: np.ndarray) -> bool:
    return bool(np.all(values >= 0) and np.allclose(values.sum(axis=-1), 1.0, atol=1e-3))


@dataclass
class Predictor:
    model: object
    class_names: list[str]
    image_size: tuple[int, int]
    info: dict = field(default_factory=dict)

    def predict_arrays(self, arrays: np.ndarray, batch_size: int = 16) -> np.ndarray:
        """Return an (N, num_classes) probability matrix."""
        raw = self.model.predict(arrays.astype(np.float32), batch_size=batch_size, verbose=0)
        raw = np.asarray(raw, dtype=np.float64)
        # Older exports output logits; newer ones end in a Softmax layer.
        return raw if _looks_like_probabilities(raw) else softmax(raw)

    def predict_images(self, images: Iterable[Image.Image], batch_size: int = 16) -> np.ndarray:
        arrays = np.stack([image_to_array(image, self.image_size) for image in images])
        return self.predict_arrays(arrays, batch_size=batch_size)


def read_json(path: Path, default=None):
    if not path.is_file():
        return default
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_predictor(model_dir: Path = MODEL_DIR) -> Predictor:
    import tensorflow as tf  # imported lazily so the module stays light for tooling

    model_path = model_dir / MODEL_FILENAME
    class_path = model_dir / CLASS_NAMES_FILENAME
    if not model_path.is_file() or not class_path.is_file():
        raise FileNotFoundError(
            f"Expected {MODEL_FILENAME} and {CLASS_NAMES_FILENAME} inside {model_dir}"
        )

    model = tf.keras.models.load_model(model_path, compile=False)
    class_names = read_json(class_path)
    info = read_json(model_dir / MODEL_INFO_FILENAME, default={}) or {}

    if len(class_names) != model.output_shape[-1]:
        raise ValueError(
            f"class_names.json has {len(class_names)} labels but the model outputs "
            f"{model.output_shape[-1]} classes."
        )

    # The input size always comes from the model itself, so a 224 or 244 model both work.
    height, width = model.input_shape[1:3]
    return Predictor(model=model, class_names=class_names, image_size=(int(height), int(width)), info=info)
