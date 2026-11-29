"""Check the exported integer score on the frozen evaluation participants."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
from PIL import Image
import torch

from .evaluate_paired import VARIANTS, accuracy, exposure, lighting, pairing, readings
from .train_skin_measurements import build_splits
from server.skin_appearance import AppearanceInputError, decode_photo
from server.skin_photo_index import PhotoSkinIndexModel, QUALIFIED_MEASUREMENT


def evaluate(model, photos, labels, participants, baseline):
    key = tuple(QUALIFIED_MEASUREMENT.split("/"))
    truth, results = {}, {variant: {} for variant in VARIANTS}
    for index, participant in enumerate(participants, 1):
        row = labels[participant]
        value = readings(row).get(key)
        if value is None:
            continue
        truth[participant] = value * 100
        try:
            photo = decode_photo(photos.read(row["photo"]))
        except AppearanceInputError:
            continue
        photo.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        for variant in VARIANTS:
            with BytesIO() as image:
                exposure(photo, variant).save(image, format="JPEG", quality=90)
                score = model.predict(image.getvalue())
            if score is not None:
                results[variant][participant] = score.points
        if index % 50 == 0:
            print(f"serving scores {index}/{len(participants)}", flush=True)
    return {
        "accuracy": {
            variant: accuracy([(truth[sid], value) for sid, value in group.items()], len(truth), baseline)
            for variant, group in results.items()
        },
        "lighting": {variant: lighting(results["original"], results[variant]) for variant in VARIANTS[1:]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("train_photos", "train_labels", "test_photos", "test_labels", "run"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    training = json.loads((args.run / "training.json").read_text(encoding="utf-8"))
    baseline = training["settings_by_field"][QUALIFIED_MEASUREMENT]["constant_baseline"] * 100
    with (ZipFile(args.train_photos) as dev_photos, ZipFile(args.train_labels) as dev_labels,
          ZipFile(args.test_photos) as test_photos, ZipFile(args.test_labels) as test_labels):
        dev, test = pairing(dev_labels, dev_photos), pairing(test_labels, test_photos)
        splits, audit = build_splits(dev, test, dev_photos, test_photos)
        if audit != training["splits"]:
            raise ValueError("Evaluation splits changed")
        model = PhotoSkinIndexModel(args.run / "app-model")
        try:
            results = {
                "heldout": evaluate(model, dev_photos, dev, splits["heldout"], baseline),
                "official": evaluate(model, test_photos, test, splits["official"], baseline),
            }
        finally:
            model.close()
    results["all_criteria_pass"] = all(
        all(values["coverage"] >= .9 and values["mae"] <= 10 for values in cohort["accuracy"].values())
        and cohort["accuracy"]["original"]["relative_mae_gain"] >= .10
        and cohort["accuracy"]["original"]["mae_gain_ci95"][0] > 0
        and all(values["retention"] >= .9 and values["p90_absolute_drift"] <= 5 for values in cohort["lighting"].values())
        for cohort in results.values()
    )
    (args.run / "app-score-validation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Exported 100-point score passed:", results["all_criteria_pass"], flush=True)
    if not results["all_criteria_pass"]:
        raise SystemExit(1)
