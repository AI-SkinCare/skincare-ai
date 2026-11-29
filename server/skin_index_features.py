"""Exposure-normalized regional skin features shared by fitting and inference."""

from hashlib import file_digest, sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import resnet18

from .skin_appearance import AppearanceInputError, FaceRegionDetector

AREAS = ("forehead", "cheek_image_left", "cheek_image_right", "chin")
ENCODER_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
FEATURE_VERSION = "resnet18-neutral-exposure-112-v1"
DETECTED_AREAS = (*AREAS, "full_face")

def crop_square(photo, box, mirror):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if min(width, height) < 24:
        return None
    side = max(width, height)
    chip = np.asarray(photo.crop(box))
    up, across = (side - height) // 2, (side - width) // 2
    chip = cv2.copyMakeBorder(chip, up, side - height - up, across, side - width - across, cv2.BORDER_REFLECT_101)
    patch = cv2.resize(chip, (112, 112), interpolation=cv2.INTER_AREA if side >= 112 else cv2.INTER_LINEAR)
    return np.ascontiguousarray(patch[:, ::-1]) if mirror else patch


def representation(patch):
    # Scale linear-light luminance by the patch median. This preserves color
    # ratios and texture while removing a uniform exposure gain before clipping.
    srgb = patch.astype(np.float32) / 255
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    lum = cv2.cvtColor(linear, cv2.COLOR_RGB2GRAY)
    scaled = np.clip(linear * (.20 / max(float(np.median(lum)), .012)), 0, 1)
    corrected = np.where(scaled <= .0031308, scaled * 12.92, 1.055 * scaled ** (1 / 2.4) - .055)
    gray = cv2.cvtColor(corrected, cv2.COLOR_RGB2GRAY)
    color = cv2.cvtColor(corrected, cv2.COLOR_RGB2LAB)
    core = np.s_[12:100, 12:100]
    stats = [np.percentile(color[:, :, channel][core], (10, 25, 50, 75, 90)) for channel in (1, 2)]
    for sigma in (1, 3, 7):
        detail = (gray - cv2.GaussianBlur(gray, (0, 0), sigma))[core]
        stats.append(np.percentile(abs(detail), (50, 75, 90, 95)))
    return corrected, np.concatenate(stats).astype(np.float32)


class SkinFeatures:
    def __init__(self, encoder_path: Path, landmark_path: Path):
        with encoder_path.open("rb") as stream:
            if file_digest(stream, sha256).hexdigest() != ENCODER_SHA256:
                raise ValueError("Unexpected ImageNet weights")
        encoder = resnet18(weights=None)
        encoder.load_state_dict(torch.load(encoder_path, map_location="cpu", weights_only=True), strict=True)
        encoder.fc = torch.nn.Identity()
        self.encoder = encoder.eval()
        self.detector = FaceRegionDetector(landmark_path)
        self.mean = torch.tensor([.485, .456, .406])[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225])[None, :, None, None]

    def close(self):
        self.detector.close()

    def boxes(self, photo, requested=DETECTED_AREAS):
        try:
            return {region.name: box for region, box in self.detector.regions(photo, requested=requested, strict=False)}
        except AppearanceInputError:
            return {}

    def patches(self, photo, boxes, variant):
        result = {}
        for name, rect in boxes.items():
            chip = crop_square(photo, rect, mirror=name == "cheek_image_right")
            if chip is not None:
                result[name, variant] = chip
        return result

    def embed(self, patches):
        if not patches:
            return {}
        images, features = zip(*(representation(chip) for chip in patches.values()), strict=True)
        tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        with torch.inference_mode():
            encoded = self.encoder((tensor - self.mean) / self.std).numpy()
        all_features = dict(zip(patches, zip(features, encoded, strict=True), strict=True))
        result = {}
        for (area, variant), (stat, embedding) in all_features.items():
            if area == "full_face":
                continue
            local = np.concatenate((stat, embedding))
            context = all_features.get(("full_face", variant))
            result[area, variant] = (stat, local, np.concatenate((local, context[1])) if context is not None else None)
        return result
