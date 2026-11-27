#!/usr/bin/env python3

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_RAW_ROOT = Path("/tmp/benchmark_data/DVS128")
DEFAULT_OUTPUT_CSV = Path("/tmp/benchmark_outputs/event_bridge/manifests/dvs128_samples.csv")

FALLBACK_CLASS_NAMES = {
    1: "hand_clapping",
    2: "right_hand_wave",
    3: "left_hand_wave",
    4: "right_arm_clockwise",
    5: "right_arm_counter_clockwise",
    6: "left_arm_clockwise",
    7: "left_arm_counter_clockwise",
    8: "arm_roll",
    9: "air_drums",
    10: "air_guitar",
    11: "other_gestures",
}


def natural_key(value):
    text = str(value)
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build a DVS128 gesture-window manifest from raw .aedat recordings "
            "and their *_labels.csv files."
        )
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
        help="DVS128 raw directory containing .aedat and *_labels.csv files.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output CSV manifest path.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Output JSON summary path. Default: <output-csv>.summary.json.",
    )
    parser.add_argument(
        "--conditions",
        nargs="*",
        default=None,
        help=(
            "Optional illumination conditions to keep, e.g. "
            "fluorescent fluorescent_led led. Default: all conditions found."
        ),
    )
    parser.add_argument(
        "--expected-subjects",
        type=int,
        default=29,
        help="Expected subject count used only for missing-recording reporting.",
    )
    parser.add_argument(
        "--duplicate-policy",
        choices=["first", "all"],
        default="first",
        help=(
            "What to do if one recording has multiple windows for the same class. "
            "'first' keeps one sample per class; 'all' keeps every annotated window."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if an .aedat file has no matching *_labels.csv file.",
    )
    return parser.parse_args()


def parse_recording_stem(stem):
    if "_" not in stem:
        raise ValueError(f"Cannot parse DVS128 recording name: {stem}")
    subject, condition = stem.split("_", 1)
    return subject, condition


def load_class_names(raw_root):
    mapping_path = raw_root / "gesture_mapping.csv"
    if not mapping_path.exists():
        return FALLBACK_CLASS_NAMES

    class_names = {}
    with mapping_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = int(row["label"])
            action = row["action"].strip().replace(" ", "_")
            class_names[label] = action
    return class_names or FALLBACK_CLASS_NAMES


def discover_conditions(aedat_paths):
    conditions = []
    seen = set()
    for path in sorted(aedat_paths, key=natural_key):
        _, condition = parse_recording_stem(path.stem)
        if condition not in seen:
            seen.add(condition)
            conditions.append(condition)
    return conditions


def read_label_rows(labels_csv):
    rows = []
    with labels_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row_index, row in enumerate(reader):
            label = int(row["class"])
            start_us = int(row["startTime_usec"])
            end_us = int(row["endTime_usec"])
            if end_us <= start_us:
                raise ValueError(f"Invalid time window in {labels_csv}: {row}")
            rows.append(
                {
                    "row_index": row_index,
                    "label": label,
                    "start_us": start_us,
                    "end_us": end_us,
                    "duration_sec": (end_us - start_us) / 1_000_000.0,
                }
            )
    return rows


def build_rows(args, class_names):
    raw_root = args.raw_root
    aedat_paths = sorted(raw_root.glob("*.aedat"), key=natural_key)
    available_conditions = discover_conditions(aedat_paths)
    selected_conditions = args.conditions or available_conditions
    selected_condition_set = set(selected_conditions)

    rows = []
    missing_label_files = []
    duplicate_windows = []
    present_recordings = set()
    labels_seen_by_recording = defaultdict(set)

    for aedat_path in aedat_paths:
        subject, condition = parse_recording_stem(aedat_path.stem)
        if condition not in selected_condition_set:
            continue

        recording_id = aedat_path.stem
        labels_csv = raw_root / f"{recording_id}_labels.csv"
        if not labels_csv.exists():
            missing_label_files.append(str(labels_csv))
            if args.strict:
                raise FileNotFoundError(labels_csv)
            continue

        present_recordings.add((subject, condition))
        by_label_seen = Counter()
        for label_row in read_label_rows(labels_csv):
            label = label_row["label"]
            by_label_seen[label] += 1
            occurrence = by_label_seen[label]
            labels_seen_by_recording[(subject, condition)].add(label)

            if occurrence > 1 and args.duplicate_policy == "first":
                duplicate_windows.append(
                    {
                        "recording_id": recording_id,
                        "label": label,
                        "class_name": class_names.get(label, f"label_{label:02d}"),
                        "occurrence": occurrence,
                    }
                )
                continue

            class_name = class_names.get(label, f"label_{label:02d}")
            sample_id = f"{recording_id}_label{label:02d}_{class_name}"
            if args.duplicate_policy == "all" and occurrence > 1:
                sample_id = f"{sample_id}_occ{occurrence:02d}"

            rows.append(
                {
                    "dataset": "DVS128",
                    "sample_id": sample_id,
                    "subject": subject,
                    "condition": condition,
                    "recording_id": recording_id,
                    "label": label,
                    "class_name": class_name,
                    "occurrence": occurrence,
                    "start_us": label_row["start_us"],
                    "end_us": label_row["end_us"],
                    "duration_sec": f"{label_row['duration_sec']:.6f}",
                    "input_aedat": str(aedat_path),
                    "labels_csv": str(labels_csv),
                }
            )

    return {
        "rows": rows,
        "available_conditions": available_conditions,
        "selected_conditions": selected_conditions,
        "present_recordings": present_recordings,
        "labels_seen_by_recording": labels_seen_by_recording,
        "missing_label_files": missing_label_files,
        "duplicate_windows": duplicate_windows,
    }


def summarize(args, build_result, class_names):
    rows = build_result["rows"]
    selected_conditions = build_result["selected_conditions"]
    present_recordings = build_result["present_recordings"]
    labels_seen_by_recording = build_result["labels_seen_by_recording"]

    subjects = [f"user{i:02d}" for i in range(1, args.expected_subjects + 1)]
    labels = sorted(class_names)

    missing_recordings = []
    missing_class_windows = []
    for subject in subjects:
        for condition in selected_conditions:
            if (subject, condition) not in present_recordings:
                missing_recordings.append(
                    {"subject": subject, "condition": condition}
                )
                continue
            seen_labels = labels_seen_by_recording[(subject, condition)]
            for label in labels:
                if label not in seen_labels:
                    missing_class_windows.append(
                        {
                            "subject": subject,
                            "condition": condition,
                            "label": label,
                            "class_name": class_names[label],
                        }
                    )

    condition_counts = Counter(row["condition"] for row in rows)
    condition_recording_counts = Counter(
        condition for _, condition in present_recordings
    )
    class_counts = Counter(str(row["label"]) for row in rows)
    subject_counts = Counter(row["subject"] for row in rows)

    return {
        "raw_root": str(args.raw_root),
        "output_csv": str(args.output_csv),
        "duplicate_policy": args.duplicate_policy,
        "available_conditions": build_result["available_conditions"],
        "selected_conditions": selected_conditions,
        "recordings_used": len(present_recordings),
        "samples_total": len(rows),
        "samples_by_condition": dict(sorted(condition_counts.items())),
        "recordings_by_condition": dict(sorted(condition_recording_counts.items())),
        "samples_by_class": {
            f"{int(label):02d}_{class_names[int(label)]}": count
            for label, count in sorted(class_counts.items(), key=lambda item: int(item[0]))
        },
        "samples_by_subject": dict(sorted(subject_counts.items(), key=lambda item: natural_key(item[0]))),
        "missing_recordings": missing_recordings,
        "missing_class_windows_in_present_recordings": missing_class_windows,
        "missing_label_files": build_result["missing_label_files"],
        "duplicate_windows_skipped": build_result["duplicate_windows"],
    }


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "sample_id",
        "subject",
        "condition",
        "recording_id",
        "label",
        "class_name",
        "occurrence",
        "start_us",
        "end_us",
        "duration_sec",
        "input_aedat",
        "labels_csv",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    class_names = load_class_names(args.raw_root)
    result = build_rows(args, class_names)
    summary = summarize(args, result, class_names)

    write_manifest(args.output_csv, result["rows"])
    summary_json = args.summary_json or args.output_csv.with_suffix(".summary.json")
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with summary_json.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote manifest: {args.output_csv}")
    print(f"Wrote summary:  {summary_json}")
    print(f"Recordings used: {summary['recordings_used']}")
    print(f"Samples total:   {summary['samples_total']}")
    print(f"Conditions:      {', '.join(summary['selected_conditions'])}")
    if summary["missing_recordings"]:
        print(f"Missing recordings: {len(summary['missing_recordings'])}")
    if summary["missing_class_windows_in_present_recordings"]:
        print(
            "Missing class windows in present recordings: "
            f"{len(summary['missing_class_windows_in_present_recordings'])}"
        )
    if summary["duplicate_windows_skipped"]:
        print(f"Duplicate class windows skipped: {len(summary['duplicate_windows_skipped'])}")


if __name__ == "__main__":
    main()
