"""Photo reference score backed by a single qualified AI Hub measurement."""

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .skin_appearance import decode_photo

INDEX_VERSION = "aihub-71645-cheek-r2-v1"
QUALIFIED_MEASUREMENT = "cheek_image_left/elasticity_r2"
AREA = "cheek_image_left"


class PhotoSkinIndex(BaseModel):
    points: int = Field(ge=0, le=100)
    version: Literal["aihub-71645-cheek-r2-v1"] = INDEX_VERSION


class PhotoSkinIndexModel:
    def __init__(self, bundle: Path):
        import numpy as np

        from .skin_index_features import ENCODER_SHA256, FEATURE_VERSION, SkinFeatures

        config = json.loads((bundle / "index.json").read_text(encoding="utf-8"))
        if (
            config["version"] != INDEX_VERSION
            or config["measurement"] != QUALIFIED_MEASUREMENT
            or config["features"] != "texture_color_resnet18"
            or config["feature_version"] != FEATURE_VERSION
            or config["encoder_sha256"] != ENCODER_SHA256
        ):
            raise ValueError("The skin index bundle does not match the qualified model.")
        weights = np.asarray(config["weights"], dtype=np.float64)
        bias = float(config["intercept"])
        if weights.shape != (534,) or not np.isfinite(weights).all() or not math.isfinite(bias):
            raise ValueError("Invalid skin index coefficients.")
        self.weights = weights
        self.intercept = bias
        self.features = SkinFeatures(bundle / "resnet18-f37072fd.pth", bundle / "face_landmarker.task")

    def close(self):
        self.features.close()

    def predict(self, data: bytes) -> PhotoSkinIndex | None:
        photo = decode_photo(data)
        boxes = self.features.boxes(photo, (AREA,))
        features = self.features.embed(self.features.patches(photo, boxes, "original"))
        local = features.get((AREA, "original"))
        if local is None:
            return None
        ratio = float(self.weights @ local[1] + self.intercept)
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            return None
        return PhotoSkinIndex(points=math.floor(ratio * 100 + 0.5))
