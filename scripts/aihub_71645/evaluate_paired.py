"""Evaluate the AI Hub 71645 experimental server against official paired data."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import statistics
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from server.skin_appearance import MODEL_VERSION, AppearanceInputError, SkinAppearanceModel, decode_photo, official_tiles


REGIONS = {
    1: ("forehead", "forehead", 1),
    5: ("cheek_image_left", "l_cheek", 5),
    6: ("cheek_image_right", "r_cheek", 5),
    8: ("chin", "chin", 8),
}
TARGETS = (("moisture", "moisture", 100), ("elasticity_r2", "elasticity_R2", 1))
VARIANTS = ("original", "underexposed_0.5ev", "overexposed_0.5ev", "left_shadow_0.75ev")

# Provisional release gates for a daily cosmetic trend, in native device units.
# The same tolerances are used for every region, before looking at test results.
MIN_SUBJECTS = 50
MIN_COVERAGE = 0.90
MIN_RELATIVE_IMPROVEMENT = 0.10
LIMITS = {"moisture": (10.0, 5.0), "elasticity_r2": (0.10, 0.05)}  # MAE, P90 exposure drift


def pairing(labels, photos):
    photo_index = {}
    for name in photos.namelist():
        item = PurePosixPath(name)
        if item.name.lower().endswith("_03_f.jpg"):
            if item.name.casefold() in photo_index:
                raise ValueError("Duplicate smartphone-front image filename")
            photo_index[item.name.casefold()] = name
    subjects = {}
    for name in labels.namelist():
        if not name.lower().endswith(".json") or name.startswith("__MACOSX/"):
            continue
        label = json.loads(labels.read(name))
        info, metadata = label["info"], label["images"]
        part = metadata["facepart"]
        if metadata["device"] != 2 or metadata["angle"] != 0 or part not in REGIONS:
            continue
        subject = str(info["id"])
        file = photo_index.get(info["filename"].casefold())
        if file is None:
            raise ValueError("Missing smartphone-front image")
        row = subjects.setdefault(subject, {"photo": file, "parts": {}})
        if row["photo"] != file or part in row["parts"]:
            raise ValueError("Unexpected duplicate photo or region for a participant")
        row["parts"][part] = label
    if not subjects:
        raise ValueError("No smartphone-front photos with device labels")
    return subjects


def readings(row):
    result = {}
    for part, label in row["parts"].items():
        region, prefix, _ = REGIONS[part]
        for name, suffix, maximum in TARGETS:
            value = (label["equipment"] or {}).get(f"{prefix}_{suffix}")
            if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= maximum:
                result[(region, name)] = float(value)
    return result


def exposure(photo, variant):
    if variant == "original":
        return photo
    rgb = np.asarray(photo, dtype=np.float32) / 255
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    if variant == "left_shadow_0.75ev":
        stops = np.linspace(-0.75, 0, photo.width, dtype=np.float32)
        linear *= 2**stops[None, :, None]
    else:
        linear *= 2 ** (-0.5 if variant == "underexposed_0.5ev" else 0.5)
    linear = np.clip(linear, 0, 1)
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.round(srgb * 255).astype("uint8"))


def app_upload(photo):
    """Approximate the app's 1600px, JPEG 0.9 upload using Pillow."""
    image = photo.copy()
    image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=90)
        return buffer.getvalue()


def inference(model, photo, variant):
    try:
        result = model.predict(app_upload(exposure(photo, variant)))
    except AppearanceInputError as err:
        return {}, str(err)
    return {
        (region, name): estimate.estimate
        for region, fields in result.measurements.items()
        for name, estimate in fields.items()
        if name in LIMITS
    }, None


def labeled_crop_inference(model, photo, row):
    """Diagnostic using the official annotation rectangle, unavailable to the live app."""
    predictions = {}
    with torch.inference_mode():
        for part, label in row["parts"].items():
            region, _, head = REGIONS[part]
            bbox = label["images"].get("bbox")
            if not bbox or tuple(label["images"][k] for k in ("width", "height")) != photo.size:
                continue
            x0, y0, x1, y1 = map(int, bbox)
            if not (0 <= x0 < x1 <= photo.width and 0 <= y0 < y1 <= photo.height):
                continue
            try:
                tiles = official_tiles(np.asarray(photo.crop((x0, y0, x1, y1))))
            except AppearanceInputError:
                continue
            values = model.measurement_models[head](tiles).sum(dim=0).tolist()
            for (name, _, scale), value in zip(TARGETS, values[:2], strict=True):
                if math.isfinite(value) and 0 <= value <= 1:
                    predictions[(region, name)] = value * scale
    return predictions


def rounded(value):
    return round(float(value), 5)


def accuracy(pairs, total, baseline):
    stats = {"pairs": len(pairs), "eligible": total, "coverage": rounded(len(pairs) / total) if total else None}
    if not pairs:
        return stats
    actual, predicted = np.array(pairs, dtype=float).T
    error = predicted - actual
    stats.update(
        mae=rounded(np.mean(abs(error))),
        rmse=rounded(np.sqrt(np.mean(error**2))),
        bias=rounded(np.mean(error)),
        pearson_r=rounded(np.corrcoef(actual, predicted)[0, 1]) if np.std(actual) and np.std(predicted) else None,
        truth_median=rounded(np.median(actual)),
        prediction_median=rounded(np.median(predicted)),
    )
    if baseline is not None:
        errors = abs(actual - baseline)
        gain = errors - abs(error)
        stats["constant_baseline_mae"] = rounded(np.mean(errors))
        stats["relative_mae_gain"] = rounded(np.mean(gain) / np.mean(errors)) if np.mean(errors) else None
        sample_indexes = np.random.default_rng(71645).integers(0, len(gain), size=(3000, len(gain)))
        stats["mae_gain_ci95"] = [rounded(q) for q in np.quantile(gain[sample_indexes].mean(axis=1), [0.025, 0.975])]
    return stats


def lighting(original, altered):
    common = original.keys() & altered.keys()
    deltas = np.array([abs(original[k] - altered[k]) for k in common])
    return {
        "paired_predictions": len(common),
        "retention": rounded(len(common) / len(original)) if original else None,
        "median_absolute_drift": rounded(np.median(deltas)) if len(deltas) else None,
        "p90_absolute_drift": rounded(np.quantile(deltas, 0.90)) if len(deltas) else None,
    }


def evaluate(model, subjects, photos):
    ordered = sorted(subjects, key=lambda sub: sha256(f"71645-v1:{sub}".encode()).digest())
    split = max(1, len(ordered) // 4)
    calibration, testing = ordered[:split], ordered[split:]
    ref = {sub: readings(subjects[sub]) for sub in ordered}
    targets = [(area, name) for area, _, _ in REGIONS.values() for name, _, _ in TARGETS]
    calibration_medians = {}
    for key in targets:
        values = [ref[sub][key] for sub in calibration if key in ref[sub]]
        if values:
            calibration_medians[key] = statistics.median(values)

    outputs = {variant: {} for variant in VARIANTS}
    diagnostic = {}
    rejections = defaultdict(Counter)
    for index, sid in enumerate(ordered, 1):
        try:
            photo = decode_photo(photos.read(subjects[sid]["photo"]))
        except AppearanceInputError:
            for variant in VARIANTS:
                outputs[variant][sid] = {}
                rejections[variant]["unreadable"] += 1
            diagnostic[sid] = {}
            continue
        diagnostic[sid] = labeled_crop_inference(model, photo, subjects[sid])
        for variant in VARIANTS:
            outputs[variant][sid], error = inference(model, photo, variant)
            if error:
                rejections[variant][error] += 1
        if index % 10 == 0 or index == len(ordered):
            print(f"{index}/{len(ordered)} completed", flush=True)

    summary = {}
    for key in targets:
        eligible = {sid: ref[sid][key] for sid in testing if key in ref[sid]}
        base = calibration_medians.get(key)
        scores = {
            variant: {sid: outputs[variant][sid][key] for sid in eligible if key in outputs[variant][sid]}
            for variant in VARIANTS
        }
        stats = {
            variant: accuracy([(eligible[sid], value) for sid, value in vals.items()], len(eligible), base)
            for variant, vals in scores.items()
        }
        effects = {variant: lighting(scores["original"], scores[variant]) for variant in VARIANTS[1:]}
        matched_diagnostic = [(y, diagnostic[sid][key]) for sid, y in eligible.items() if key in diagnostic[sid]]
        max_mae, max_drift = LIMITS[key[1]]
        failed = []
        for variant, score in stats.items():
            if (score["pairs"] < MIN_SUBJECTS or (score["coverage"] or 0) < MIN_COVERAGE
                    or score.get("mae", math.inf) > max_mae):
                failed.append(f"{variant}:coverage_or_mae")
        main = stats["original"]
        if ((main.get("relative_mae_gain") or 0) < MIN_RELATIVE_IMPROVEMENT
                or main.get("mae_gain_ci95", [0])[0] <= 0):
            failed.append("original:constant_baseline")
        for variant, effect in effects.items():
            drift = effect["p90_absolute_drift"]
            if (effect["retention"] or 0) < MIN_COVERAGE or drift is None or drift > max_drift:
                failed.append(f"{variant}:stability")
        summary["/".join(key)] = {
            "calibration_constant": rounded(base) if base is not None else None,
            "accuracy": stats, "lighting": effects,
            "diagnostic_official_boxes": accuracy(matched_diagnostic, len(eligible), base),
            "failed_checks": failed, "passes_numeric_gates": not failed,
        }
    return {
        "dataset": "AI Hub 71645, official Validation, smartphone frontal",
        "model_version": MODEL_VERSION,
        "subjects": len(ordered),
        "constant_baseline_calibration_subjects": len(calibration),
        "test_subjects": len(testing),
        "calibration_test_subject_overlap": len(set(calibration) & set(testing)),
        "checkpoint_training_subject_exclusion_verified": False,
        "real_repeated_lighting_available": False,
        "lighting_method": "sRGB linear-light perturbations before approximating the iOS upload",
        "thresholds": {"minimum_subjects": MIN_SUBJECTS, "minimum_coverage": MIN_COVERAGE,
                       "minimum_baseline_mae_improvement": MIN_RELATIVE_IMPROVEMENT, "limits_mae_and_p90_drift": LIMITS},
        "input_rejections_all_subjects": rejections,
        "metrics": summary,
        "eligible_for_app_score": [],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--model-root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with ZipFile(args.photos) as photos, ZipFile(args.labels) as labels:
        subjects = pairing(labels, photos)
        model = SkinAppearanceModel(args.model_root)
        try:
            summary = evaluate(model, subjects, photos)
        finally:
            model.close()
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
