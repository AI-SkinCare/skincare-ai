"""Experimental facial skin grades and device-scale estimates from AI Hub 71645."""

from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
from threading import Lock
import time

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel


MODEL_VERSION = "aihub-71645-resnet50"
PATCH_SIZE = 128  # Resolution in the shipped checkpoint's Evaluation.txt.
MAX_PIXELS = 24_000_000

# The source model uses JSON key order. The AI Hub JSON example labels the
# cheek as pore then pigmentation. Forehead classification is withheld until
# the order of its 15 output logits can be verified.
HEADS = {
    2: (("wrinkle", 7),),
    3: (("wrinkle", 7),),
    5: (("pore", 6), ("pigmentation", 6)),
    7: (("lip_dryness", 5),),
    8: (("sagging", 7),),
}

# Order and normalization come from the archive's data_loader.norm_reg().
MEASUREMENT_HEADS = {
    0: (("pigmentation_spot_count", 350, "estimated_count"),),
    1: (("moisture", 100, "device_scale"), ("elasticity_r2", 1, "ratio")),
    3: (("wrinkle_ra", 100, "device_scale"),),
    5: (("moisture", 100, "device_scale"), ("elasticity_r2", 1, "ratio"), ("pore", 3000, "device_scale")),
    8: (("moisture", 100, "device_scale"), ("elasticity_r2", 1, "ratio")),
}


class AppearanceInputError(ValueError):
    pass


class AppearanceGrade(BaseModel):
    grade: int
    max_grade: int


class MeasurementEstimate(BaseModel):
    estimate: float
    unit: str


class AppearanceResult(BaseModel):
    model_version: str = MODEL_VERSION
    roi_method: str = "mediapipe_front_v1"
    quality_status: str = "experimental"
    withheld_grade_regions: dict[str, str]
    withheld_measurements: dict[str, list[str]]
    grades: dict[str, dict[str, AppearanceGrade]]
    measurements: dict[str, dict[str, MeasurementEstimate]]
    inference_ms: int


@dataclass(frozen=True)
class Region:
    name: str
    head: int
    landmarks: tuple[int, ...]
    padding: tuple[float, float, float, float]


# Left/right refer to the image. Paired regions share one model as in
# the official code. Padding is a fraction of face width and height.
REGIONS = (
    Region("full_face", 0, (10, 152, 234, 454), (.010, .015, .010, .010)),
    Region("forehead", 1, (10, 105, 66, 296, 334), (.025, .020, .025, .010)),
    Region("glabella", 2, (107, 336, 9, 168), (.018, .025, .018, .012)),
    Region("eye_image_left", 3, (33, 246, 161, 163, 144, 130), (.070, .035, .015, .040)),
    Region("eye_image_right", 3, (263, 466, 388, 390, 373, 359), (.015, .035, .070, .040)),
    Region("cheek_image_left", 5, (93, 50, 117, 123, 206, 205, 187), (.012, .030, .012, .035)),
    Region("cheek_image_right", 5, (323, 280, 346, 352, 426, 425, 411), (.012, .030, .012, .035)),
    Region("lip", 7, (61, 291, 0, 17), (.018, .015, .018, .015)),
    Region("chin", 8, (200, 199, 152, 176, 400), (.070, .010, .070, .010)),
)


def decode_photo(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_PIXELS:
                raise AppearanceInputError("사진 해상도가 너무 높습니다.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise AppearanceInputError("JPEG 또는 PNG 사진을 읽을 수 없습니다.") from exc


def official_tiles(crop, *, full_face=False):
    """Reproduce the v1 checkpoint's BGR, padding and split-tile preprocessing."""
    import cv2
    import numpy as np
    import torch

    height, width = crop.shape[:2]
    if min(height, width) < 24:
        raise AppearanceInputError("분석 부위가 작습니다. 얼굴이 더 크게 나오도록 정면에서 찍어 주세요.")
    bgr = np.ascontiguousarray(crop[:, :, ::-1])
    if full_face:
        tile = cv2.resize(bgr, (PATCH_SIZE, PATCH_SIZE))
        return torch.from_numpy(tile).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    scale = PATCH_SIZE / max(height, width)
    resized = cv2.resize(bgr, (int(width * scale), int(height * scale)))
    height, width = resized.shape[:2]
    if min(height, width) < PATCH_SIZE // 2:
        resized = cv2.resize(resized, (width * 2, height * 2))
        canvas_shape = (PATCH_SIZE, 2 * PATCH_SIZE, 3) if height < width else (2 * PATCH_SIZE, PATCH_SIZE, 3)
    else:
        canvas_shape = (PATCH_SIZE, PATCH_SIZE, 3)
    canvas = np.zeros(canvas_shape, dtype=np.uint8)
    height, width = resized.shape[:2]
    canvas[:height, :width] = resized
    tiles = [canvas[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
             for y in range(0, canvas.shape[0], PATCH_SIZE)
             for x in range(0, canvas.shape[1], PATCH_SIZE)]
    return torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float().div_(255)


def load_resnet(root: Path, index: int, outputs: int):
    import torch
    from torchvision.models import resnet50

    checkpoint = torch.load(root / str(index) / "state_dict.bin", map_location="cpu", weights_only=True)
    model = resnet50(weights=None, num_classes=outputs)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval()


class FaceRegionDetector:
    def __init__(self, landmarker: Path):
        import mediapipe as mp

        self.mp = mp
        self.detector_lock = Lock()
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=landmarker.read_bytes()),
            num_faces=2,
            output_facial_transformation_matrixes=True,
        )
        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def close(self):
        with self.detector_lock:
            self.detector.close()

    def regions(self, image: Image.Image, *, requested=None, strict=True):
        import numpy as np

        detection = image.copy()
        detection.thumbnail((1600, 1600))
        frame = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.asarray(detection))
        with self.detector_lock:
            detected = self.detector.detect(frame)
        if len(detected.face_landmarks) != 1:
            raise AppearanceInputError("한 사람의 얼굴이 선명하게 보이는 정면 사진을 넣어 주세요.")
        matrix = detected.facial_transformation_matrixes[0]
        yaw = math.degrees(math.atan2(-matrix[2, 0], math.hypot(matrix[0, 0], matrix[1, 0])))
        if abs(yaw) > 20:
            raise AppearanceInputError("정면 사진에서 피부 부위를 분석할 수 있습니다.")
        points = np.array([(point.x * image.width, point.y * image.height) for point in detected.face_landmarks[0]])
        face_width = abs(points[454, 0] - points[234, 0])
        face_height = abs(points[152, 1] - points[10, 1])
        for region in REGIONS:
            if requested is not None and region.name not in requested:
                continue
            subset = points[list(region.landmarks)]
            x, y = subset.min(axis=0)
            right, bottom = subset.max(axis=0)
            left_margin, top_margin, right_margin, bottom_margin = region.padding
            x0, y0 = math.floor(x - left_margin * face_width), math.floor(y - top_margin * face_height)
            x1, y1 = math.ceil(right + right_margin * face_width), math.ceil(bottom + bottom_margin * face_height)
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                if strict:
                    raise AppearanceInputError("얼굴이 사진 밖으로 잘렸습니다. 얼굴 전체가 나오도록 찍어 주세요.")
                continue
            yield region, (x0, y0, x1, y1)


class SkinAppearanceModel(FaceRegionDetector):
    def __init__(self, root: Path):
        self.grade_models = {
            index: load_resnet(root / "weights", index, sum(count for _, count in heads))
            for index, heads in HEADS.items()
        }
        self.measurement_models = {
            index: load_resnet(root / "regression", index, len(heads))
            for index, heads in MEASUREMENT_HEADS.items()
        }
        super().__init__(root / "face_landmarker.task")

    def predict(self, data: bytes) -> AppearanceResult:
        import numpy as np
        import torch

        start = time.perf_counter()
        image = decode_photo(data)
        grades = {}
        measurements = {}
        withheld_measurements = {}
        with torch.inference_mode():
            for region, box in self.regions(image):
                tiles = official_tiles(np.asarray(image.crop(box)), full_face=region.head == 0)
                if region.head in self.grade_models:
                    logits = self.grade_models[region.head](tiles).sum(dim=0)
                    if not torch.isfinite(logits).all():
                        raise RuntimeError("Nonfinite grade output")
                    groups = logits.split([count for _, count in HEADS[region.head]])
                    grades[region.name] = {
                        name: AppearanceGrade(grade=int(group.argmax()), max_grade=count - 1)
                        for (name, count), group in zip(HEADS[region.head], groups, strict=True)
                    }
                if region.head in self.measurement_models:
                    values = self.measurement_models[region.head](tiles).sum(dim=0).tolist()
                    estimate = {}
                    for (name, scale, unit), value in zip(MEASUREMENT_HEADS[region.head], values, strict=True):
                        if math.isfinite(value) and 0 <= value <= 1:
                            estimate[name] = MeasurementEstimate(estimate=round(value * scale, 4), unit=unit)
                        else:
                            withheld_measurements.setdefault(region.name, []).append(name)
                    if estimate:
                        measurements[region.name] = estimate
        return AppearanceResult(
            grades=grades,
            withheld_grade_regions={"forehead": "unverified_label_order"},
            measurements=measurements,
            withheld_measurements=withheld_measurements,
            inference_ms=round((time.perf_counter() - start) * 1000),
        )
