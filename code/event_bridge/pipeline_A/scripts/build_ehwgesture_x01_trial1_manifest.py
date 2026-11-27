#!/usr/bin/env python3

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_DATAEVENT_ROOT = Path("/tmp/benchmark_data/EHWGesture/DataEvent/X01")
DEFAULT_TRIGGER_ROOT = Path("/tmp/benchmark_data/EHWGesture/Annotations/GestureTriggers/X01")
DEFAULT_OUTPUT_CSV = Path("/tmp/benchmark_outputs/event_bridge/pipeline_A/manifests/ehwgesture_x01_trial1_samples.csv")
DEFAULT_OUTPUT_SUMMARY = Path("/tmp/benchmark_outputs/event_bridge/pipeline_A/manifests/ehwgesture_x01_trial1_samples.summary.json")

SENSOR_WIDTH = 320
SENSOR_HEIGHT = 240
WINDOW_DURATION_SEC = 6.0

LABEL_MAP = {
    "FT": 0,
    "NOSE": 1,
    "OC": 2,
    "PS": 3,
    "TR": 4,
}

SPEED_MAP = {
    "F": "fast",
    "N": "normal",
    "S": "slow",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build the EHWGesture Pipeline A manifest for subject X01, using only "
            "trial-1 .aedat4 recordings."
        )
    )
    parser.add_argument(
        "--dataevent-root",
        type=Path,
        default=DEFAULT_DATAEVENT_ROOT,
        help="Root folder containing X01 DataEvent recordings.",
    )
    parser.add_argument(
        "--trigger-root",
        type=Path,
        default=DEFAULT_TRIGGER_ROOT,
        help="Root folder containing X01 GestureTriggers CSV files.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output manifest CSV path.",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=DEFAULT_OUTPUT_SUMMARY,
        help="Output summary JSON path.",
    )
    return parser.parse_args()


def parse_recording_code(file_stem):
    code = file_stem.replace("dvSave_", "")
    if code.startswith("NOSE"):
        gesture_family = "NOSE"
        speed = "unspecified"
    elif code.startswith("TR"):
        gesture_family = "TR"
        speed = "unspecified"
    else:
        gesture_family = code[:2]
        speed = SPEED_MAP.get(code[2], "unspecified")
    trial = int(code[-1])
    return code, gesture_family, speed, trial


def load_trigger_times(path):
    if path is None or not path.exists():
        return []
    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    return [float(row["Time"]) for row in rows]


def find_trial1_recordings(dataevent_root, trigger_root):
    recordings = []
    for aedat4_path in sorted(dataevent_root.rglob("*.aedat4")):
        stem = aedat4_path.stem
        if not stem.endswith("1"):
            continue

        code, gesture_family, speed, trial = parse_recording_code(stem)
        if trial != 1:
            continue

        x_dir = aedat4_path.parents[1].name
        subject, hand = x_dir.split("_", 1)
        hand = hand.replace("RIGHT", "RIGHT").replace("LEFT", "LEFT")

        trigger_dir = trigger_root / hand.title() / code
        trigger_csv = trigger_dir / f"{code}_triggers.csv"
        if gesture_family == "TR" and not trigger_csv.exists():
            trigger_csv = None

        trigger_times = load_trigger_times(trigger_csv)
        if trigger_times:
            central_trigger_sec = min(trigger_times, key=lambda t: abs(t - 10.0))
            window_rule = "6s centered on trigger nearest 10s"
        else:
            central_trigger_sec = 10.0
            window_rule = "central 6s window (no gesture triggers)"

        recordings.append(
            {
                "sample_id": f"{subject}_{hand}_{code}",
                "subject": subject,
                "hand": hand,
                "gesture_family": gesture_family,
                "gesture_code": code,
                "speed": speed,
                "trial": trial,
                "label": LABEL_MAP[gesture_family],
                "input_aedat4": str(aedat4_path),
                "trigger_csv": "" if trigger_csv is None else str(trigger_csv),
                "trigger_count": len(trigger_times),
                "central_trigger_sec": f"{central_trigger_sec:.6f}",
                "window_start_sec": f"{central_trigger_sec - WINDOW_DURATION_SEC / 2.0:.6f}",
                "window_end_sec": f"{central_trigger_sec + WINDOW_DURATION_SEC / 2.0:.6f}",
                "window_duration_sec": f"{WINDOW_DURATION_SEC:.6f}",
                "selection_rule": window_rule,
                "sensor_width": SENSOR_WIDTH,
                "sensor_height": SENSOR_HEIGHT,
            }
        )
    return recordings


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_summary(rows):
    by_hand = Counter(row["hand"] for row in rows)
    by_class = Counter(row["gesture_family"] for row in rows)
    by_speed = Counter(row["speed"] for row in rows)
    sample_tree = defaultdict(lambda: defaultdict(list))
    for row in rows:
        sample_tree[row["hand"]][row["gesture_family"]].append(row["sample_id"])
    return {
        "dataset": "EHWGesture",
        "subject": "X01",
        "selection": "trial1_only",
        "samples_total": len(rows),
        "window_duration_sec": WINDOW_DURATION_SEC,
        "sensor_width": SENSOR_WIDTH,
        "sensor_height": SENSOR_HEIGHT,
        "counts_by_hand": dict(sorted(by_hand.items())),
        "counts_by_class": dict(sorted(by_class.items())),
        "counts_by_speed": dict(sorted(by_speed.items())),
        "sample_tree": {
            hand: {gesture: ids for gesture, ids in sorted(classes.items())}
            for hand, classes in sorted(sample_tree.items())
        },
    }


def main():
    args = parse_args()
    rows = find_trial1_recordings(args.dataevent_root, args.trigger_root)
    if not rows:
        raise RuntimeError(f"No X01 trial-1 .aedat4 files found under {args.dataevent_root}")

    write_manifest(args.output_csv, rows)

    summary = build_summary(rows)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    with args.output_summary.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"Written manifest: {args.output_csv}")
    print(f"Written summary:  {args.output_summary}")
    print(f"Sample count:     {len(rows)}")


if __name__ == "__main__":
    main()
