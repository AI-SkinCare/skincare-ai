"""Isolate preprocessing effects in the 2023 AI Hub checkpoints."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from .evaluate_paired import REGIONS, TARGETS, accuracy, pairing, readings
from server.skin_appearance import decode_photo, load_resnet, official_tiles


def evaluate(photos, labels, assets):
    subjects = pairing(labels, photos)
    models = {part: load_resnet(assets / "regression", part, count) for part, count in [(1, 2), (5, 3), (8, 2)]}
    variants = ("archive_bgr_sum", "rgb_sum", "bgr_tile_mean", "bgr_single_square")
    records = defaultdict(list)
    counts = Counter()
    tiles_count = defaultdict(Counter)
    omitted = defaultdict(Counter)
    with torch.inference_mode():
        for row in subjects.values():
            photo = decode_photo(photos.read(row["photo"]))
            truth = readings(row)
            for part, label in row["parts"].items():
                name, _, head = REGIONS[part]
                metadata = label["images"]
                bbox = metadata.get("bbox")
                if not bbox or (metadata["width"], metadata["height"]) != photo.size:
                    continue
                box = tuple(map(int, bbox))
                chip = np.asarray(photo.crop(box))
                if min(chip.shape[:2]) < 24:
                    continue
                model = models[head]
                tiles = official_tiles(chip)
                bgr = model(tiles)
                rgb = model(tiles[:, [2, 1, 0], :, :])
                square = model(official_tiles(chip, full_face=True))
                results = (bgr.sum(0), rgb.sum(0), bgr.mean(0), square[0])
                tiles_count[name][len(tiles)] += 1
                for target_index, (target, _, scale) in enumerate(TARGETS):
                    if (name, target) not in truth:
                        continue
                    label_value = truth[name, target]
                    counts[(name, target)] += 1
                    for variant, prediction in zip(variants, results, strict=True):
                        raw = float(prediction[target_index])
                        if not math.isfinite(raw):
                            continue
                        records[(name, target, variant)].append((label_value, raw * scale))
                        if not 0 <= raw <= 1:
                            omitted[(name, target)][variant] += 1
    fields = {}
    for group, count in counts.items():
        fields["/".join(group)] = {
            variant: {
                **accuracy(records[(*group, variant)], count, None),
                "outside_device_scale": omitted[group][variant],
            }
            for variant in variants
        }
    return {
        "subjects": len(subjects),
        "crops": "official paired rectangles from the earlier audit cohort",
        "reference_preprocessing": "original archive code reads BGR and sums elongated tiles",
        "tiles_by_region": tiles_count,
        "metrics_before_range_filter": fields,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with ZipFile(args.photos) as photos, ZipFile(args.labels) as labels:
        result = evaluate(photos, labels, args.model_root)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
