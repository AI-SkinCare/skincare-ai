"""Train and qualify AI Hub 71645 regressors with participant-disjoint splits."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import time
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from .evaluate_paired import (
    LIMITS, MIN_COVERAGE, MIN_RELATIVE_IMPROVEMENT, MIN_SUBJECTS, VARIANTS,
    accuracy, lighting, pairing, readings,
)
from .skin_features import SkinFeatures
from server.skin_appearance import AppearanceInputError
from server.skin_index_features import AREAS, ENCODER_SHA256, FEATURE_VERSION


FEATURE_NAMES = ("texture_color", "texture_color_resnet18", "texture_color_resnet18_face_context")
PENALTIES = (.01, .1, 1., 5.)
TARGETS = tuple((area, name) for area in AREAS for name in LIMITS)


def sorted_people(people):
    return sorted(people, key=lambda sid: sha256(f"skin-measurement-v1:{sid}".encode()).digest())


def build_splits(development, official, development_photos, official_photos):
    overlap = set(development) & set(official)
    eligible = sorted_people(development.keys() - overlap)
    heldout, tuning = max(1, int(len(eligible) * .20)), max(1, int(len(eligible) * .15))
    splits = {
        "fit": eligible[heldout + tuning:],
        "tuning": eligible[heldout:heldout + tuning],
        "heldout": eligible[:heldout],
        "official": sorted_people(official),
    }
    fingerprints = set()
    duplicates = Counter()
    split_fingerprints = {}
    for cohort in ("official", "heldout", "tuning", "fit"):
        pack, rows = (official_photos, official) if cohort == "official" else (development_photos, development)
        retained = []
        group_fingerprint = sha256()
        for sid in splits[cohort]:
            digest = sha256(pack.read(rows[sid]["photo"])).digest()
            if digest in fingerprints:
                duplicates[cohort] += 1
                continue
            fingerprints.add(digest)
            retained.append(sid)
            group_fingerprint.update(digest)
        splits[cohort] = retained
        split_fingerprints[cohort] = group_fingerprint.hexdigest()
    people = [sid for cohort in splits.values() for sid in cohort]
    if len(set(people)) != len(people) or min(map(len, splits.values())) < MIN_SUBJECTS:
        raise ValueError("Insufficient independent people after split auditing")
    return splits, {
        "overlapping_ids_in_source_archives_excluded_from_development": len(overlap),
        "exact_duplicate_images_excluded": duplicates,
        "final_counts": {key: len(rows) for key, rows in splits.items()},
        "split_photo_fingerprints": split_fingerprints,
        "participant_overlap": 0,
        "exact_image_overlap": 0,
    }


def features_for(extractor, pack, rows, people, stage):
    results = {}
    start = time.monotonic()
    for index, sid in enumerate(people, 1):
        variants = (VARIANTS[0], VARIANTS[1 + index % 3]) if stage == "fit" else VARIANTS
        try:
            features = extractor.from_photo(pack.read(rows[sid]["photo"]), variants, reuse_original_boxes=stage == "fit")
        except AppearanceInputError:
            features = {}
        results[sid] = (readings(rows[sid]), features)
        if index % 50 == 0 or index == len(people):
            print(f"{stage} features {index}/{len(people)} ({time.monotonic() - start:.0f}s)", flush=True)
    return results


def training_rows(fit, key, feature_index):
    area = key[0]
    examples, answers = [], []
    for truth, features in fit.values():
        if key not in truth:
            continue
        for (region, _), pair in features.items():
            if region == area and pair[feature_index] is not None:
                examples.append(pair[feature_index])
                answers.append(truth[key])
    if not examples:
        return None
    return np.stack(examples).astype(np.float64), np.array(answers, dtype=np.float64)


def ridge_candidates(matrix, answers):
    center = matrix.mean(0)
    scale = np.maximum(matrix.std(0), 1e-5)
    standardized = (matrix - center) / scale
    intercept = answers.mean()
    gram = standardized.T @ standardized / len(answers)
    response = standardized.T @ (answers - intercept) / len(answers)
    eig, vectors = np.linalg.eigh(gram)
    rotated = vectors.T @ response
    for penalty in PENALTIES:
        weights = (vectors @ (rotated / (eig + penalty))) / scale
        yield penalty, weights, float(intercept - center @ weights)


def prediction_groups(rows, key, candidate, *, bounded):
    area, target = key
    result = {variant: {} for variant in VARIANTS}
    eligible = {sid: truth[key] for sid, (truth, _) in rows.items() if key in truth}
    ceiling = 100 if target == "moisture" else 1
    feature_index, coefficients, intercept = candidate
    for sid in eligible:
        for variant in VARIANTS:
            feature = rows[sid][1].get((area, variant))
            if feature is None or feature[feature_index] is None:
                continue
            estimate = float(coefficients @ feature[feature_index] + intercept)
            if math.isfinite(estimate) and (not bounded or 0 <= estimate <= ceiling):
                result[variant][sid] = estimate
    return eligible, result


def selection_loss(rows, key, candidate):
    truth, groups = prediction_groups(rows, key, candidate, bounded=False)
    max_mae, max_drift = LIMITS[key[1]]
    if not truth or any(len(vals) / len(truth) < MIN_COVERAGE for vals in groups.values()):
        return math.inf
    mae = [np.mean([abs(value - truth[sid]) for sid, value in vals.items()]) for vals in groups.values()]
    effects = [lighting(groups["original"], groups[v])["p90_absolute_drift"] for v in VARIANTS[1:]]
    worst_drift = max(drift if drift is not None else math.inf for drift in effects)
    return max(mae) / max_mae + max(0, worst_drift / max_drift - 1)


def fit_models(fit, tuning):
    coefficients = {}
    settings = {}
    for key in TARGETS:
        best = None
        best_loss = math.inf
        values = [truth[key] for truth, _ in fit.values() if key in truth]
        for feature_index, kind in enumerate(FEATURE_NAMES):
            data = training_rows(fit, key, feature_index)
            if data is None:
                continue
            matrix, answers = data
            for penalty, weights, intercept in ridge_candidates(matrix, answers):
                candidate = (feature_index, weights, intercept)
                loss = selection_loss(tuning, key, candidate)
                if loss < best_loss:
                    best_loss = loss
                    best = (kind, penalty, candidate, len(answers))
        if best is None or not values:
            raise ValueError(f"No valid fit for {key}")
        kind, penalty, candidate, count = best
        coefficients[key] = candidate
        settings["/".join(key)] = dict(
            features=kind, penalty=penalty, training_observations=count,
            tuning_loss=round(float(best_loss), 5), constant_baseline=statistics.median(values),
        )
        print("/".join(key), kind, "penalty", penalty, flush=True)
    return coefficients, settings


def quality(rows, models, settings):
    results = {}
    for key, candidate in models.items():
        name = "/".join(key)
        eligible, groups = prediction_groups(rows, key, candidate, bounded=True)
        baseline = settings[name]["constant_baseline"]
        readings_by_light = {
            variant: accuracy([(eligible[sid], value) for sid, value in vals.items()], len(eligible), baseline)
            for variant, vals in groups.items()
        }
        effects = {variant: lighting(groups["original"], groups[variant]) for variant in VARIANTS[1:]}
        max_mae, max_drift = LIMITS[key[1]]
        failures = []
        for variant, measures in readings_by_light.items():
            if (measures["pairs"] < MIN_SUBJECTS or (measures["coverage"] or 0) < MIN_COVERAGE
                    or measures.get("mae", math.inf) > max_mae):
                failures.append(f"{variant}:coverage_or_mae")
        main = readings_by_light["original"]
        if ((main.get("relative_mae_gain") or 0) < MIN_RELATIVE_IMPROVEMENT
                or main.get("mae_gain_ci95", [0])[0] <= 0):
            failures.append("original:constant_baseline")
        for variant, measures in effects.items():
            drift = measures["p90_absolute_drift"]
            if (measures["retention"] or 0) < MIN_COVERAGE or drift is None or drift > max_drift:
                failures.append(f"{variant}:stability")
        results[name] = {
            "accuracy": readings_by_light, "lighting": effects,
            "passes": not failures, "failed_checks": failures,
        }
    return results


def save_candidate(dest, models, settings, audits):
    arrays = {"/".join(key): np.append(fields[1], fields[2]) for key, fields in models.items()}
    np.savez(dest / "measurement-heads.npz", **arrays)
    card = {"feature_version": FEATURE_VERSION, "encoder_sha256": ENCODER_SHA256,
            "settings_by_field": settings, "splits": audits}
    (dest / "training.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_candidate(dest, audits):
    card = json.loads((dest / "training.json").read_text(encoding="utf-8"))
    if card["splits"] != audits or card["feature_version"] != FEATURE_VERSION or card["encoder_sha256"] != ENCODER_SHA256:
        raise ValueError("Frozen candidate belongs to different input data or encoder")
    settings = card["settings_by_field"]
    with np.load(dest / "measurement-heads.npz", allow_pickle=False) as arrays:
        models = {}
        for key in TARGETS:
            name = "/".join(key)
            values = arrays[name]
            models[key] = (FEATURE_NAMES.index(settings[name]["features"]), values[:-1], float(values[-1]))
    return models, settings


def run(arguments):
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    with (ZipFile(arguments.train_photos) as dev_photos, ZipFile(arguments.train_labels) as dev_labels,
          ZipFile(arguments.test_photos) as official_photos, ZipFile(arguments.test_labels) as official_labels):
        development = pairing(dev_labels, dev_photos)
        official = pairing(official_labels, official_photos)
        splits, audits = build_splits(development, official, dev_photos, official_photos)
        print(json.dumps(audits, ensure_ascii=False), flush=True)
        arguments.output.mkdir(parents=True, exist_ok=arguments.evaluate_only)
        if (arguments.output / "evaluation.json").exists():
            raise FileExistsError("This candidate already has a completed evaluation")
        feature_model = SkinFeatures(arguments.encoder, arguments.landmarker)
        try:
            if arguments.evaluate_only:
                models, settings = read_candidate(arguments.output, audits)
            else:
                fit = features_for(feature_model, dev_photos, development, splits["fit"], "fit")
                tuning = features_for(feature_model, dev_photos, development, splits["tuning"], "tuning")
                models, settings = fit_models(fit, tuning)
                save_candidate(arguments.output, models, settings, audits)
            print("Candidate frozen before held-out inference", flush=True)
            fresh_rows = features_for(feature_model, dev_photos, development, splits["heldout"], "heldout")
            official_rows = features_for(feature_model, official_photos, official, splits["official"], "official")
        finally:
            feature_model.close()
    evaluation = {"heldout": quality(fresh_rows, models, settings), "official": quality(official_rows, models, settings)}
    passed = sorted(key for key, status in evaluation["heldout"].items() if status["passes"] and evaluation["official"][key]["passes"])
    report = {
        "dataset": "AI Hub 71645 smartphone-front, one photo per participant",
        "lighting": "synthetic linear-RGB exposure and asymmetric shadow. No paired real-light recaptures.",
        "splits": audits,
        "candidate_selected_once_using_tuning_people": True,
        "criteria": {"minimum_subjects": MIN_SUBJECTS, "minimum_coverage": MIN_COVERAGE,
                     "minimum_relative_mae_gain": MIN_RELATIVE_IMPROVEMENT, "limits_mae_and_p90_drift": LIMITS,
                     "passes_both_heldout_and_official_cohort": True},
        "eligible_for_app_score": passed,
        **evaluation,
    }
    (arguments.output / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Eligible for app score:", passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("train_photos", "train_labels", "test_photos", "test_labels"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--landmarker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluate-only", action="store_true")
    run(parser.parse_args())
