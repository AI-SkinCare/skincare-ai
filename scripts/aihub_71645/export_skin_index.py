"""Export only the head qualified by both evaluation cohorts."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from .train_skin_measurements import read_candidate
from server.skin_photo_index import INDEX_VERSION, QUALIFIED_MEASUREMENT


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--landmarker", type=Path, required=True)
    args = parser.parse_args()

    evaluation = json.loads((args.run / "evaluation.json").read_text(encoding="utf-8"))
    if (QUALIFIED_MEASUREMENT not in evaluation["eligible_for_app_score"]
            or not all(evaluation[cohort][QUALIFIED_MEASUREMENT]["passes"] for cohort in ("heldout", "official"))
            or evaluation["splits"]["participant_overlap"]
            or evaluation["splits"]["exact_image_overlap"]):
        raise ValueError("No eligible independently evaluated head")

    coefficients, settings = read_candidate(args.run, evaluation["splits"])
    _, weights, bias = coefficients[tuple(QUALIFIED_MEASUREMENT.split("/"))]
    card = json.loads((args.run / "training.json").read_text(encoding="utf-8"))
    bundle = args.run / "app-model"
    bundle.mkdir(exist_ok=False)
    copyfile(args.encoder, bundle / "resnet18-f37072fd.pth")
    copyfile(args.landmarker, bundle / "face_landmarker.task")
    payload = {
        "version": INDEX_VERSION, "measurement": QUALIFIED_MEASUREMENT,
        "encoder_sha256": card["encoder_sha256"], "feature_version": card["feature_version"],
        "features": settings[QUALIFIED_MEASUREMENT]["features"], "weights": weights.tolist(), "intercept": bias,
    }
    (bundle / "index.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
