#!/usr/bin/env python3

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_PIPELINE_A_MANIFEST = Path(
    "/tmp/benchmark_outputs/event_bridge/pipeline_A/manifests/ehwgesture_x01_trial1_samples.csv"
)
DEFAULT_KINECT_ROOT = Path("/tmp/benchmark_data/EHWGesture/DataKinects/X01")
DEFAULT_OUTPUT_CSV = Path(
    "/tmp/benchmark_outputs/event_bridge/pipeline_B/manifests/ehwgesture_x01_trial1_master_rgb_samples.csv"
)
DEFAULT_OUTPUT_SUMMARY = Path(
    "/tmp/benchmark_outputs/event_bridge/pipeline_B/manifests/ehwgesture_x01_trial1_master_rgb_samples.summary.json"
)

CROP_LEFT = 400
CROP_TOP = 200
CROP_RIGHT = 1200
CROP_BOTTOM = 600
CROP_WIDTH = CROP_RIGHT - CROP_LEFT
CROP_HEIGHT = CROP_BOTTOM - CROP_TOP
VIDEO_FPS = 30.0
LAG_FPS = 120.0
WINDOW_DURATION_SEC = 6.0


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build the EHWGesture Pipeline B manifest for X01 trial-1 master RGB "
            "videos, aligned to the same gesture instant used in Pipeline A."
        )
    )
    parser.add_argument(
        "--pipeline-a-manifest",
        type=Path,
        default=DEFAULT_PIPELINE_A_MANIFEST,
        help="Pipeline A EHWGesture manifest used as the source list of 22 samples.",
    )
    parser.add_argument(
        "--kinect-root",
        type=Path,
        default=DEFAULT_KINECT_ROOT,
        help="Root folder containing X01 Kinect RGB/depth recordings and lag metadata.",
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


def read_csv_rows(path):
    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows found in CSV: {path}")
    return rows


def read_lag_table(path):
    rows = read_csv_rows(path)
    return {row["Task"]: int(row["Lag (at 120 fps)"]) for row in rows}


def build_rgb_path(subject, hand, gesture_code):
    hand_title = hand.title()
    return (
        Path("/tmp/benchmark_data/EHWGesture/DataKinects")
        / subject
        / hand_title
        / "rgb"
        / f"Prova_{gesture_code}"
        / f"master_{gesture_code}.mp4"
    )


def build_aligned_sync_path(subject, hand, gesture_code):
    hand_title = hand.title()
    return (
        Path("/tmp/benchmark_data/EHWGesture/DataKinects")
        / subject
        / hand_title
        / "metadata"
        / "AlignedTimestamps"
        / f"{gesture_code}_sync_frames.csv"
    )


def build_rows(pipeline_a_rows, kinect_root):
    lag_tables = {}
    out_rows = []

    for row in pipeline_a_rows:
        subject = row["subject"]
        hand = row["hand"]
        gesture_code = row["gesture_code"]

        lag_csv = (
            kinect_root
            / hand.title()
            / f"{subject}_{'L' if hand == 'LEFT' else 'R'}_lags.csv"
        )
        if lag_csv not in lag_tables:
            lag_tables[lag_csv] = read_lag_table(lag_csv)

        if gesture_code in lag_tables[lag_csv]:
            lag_frames = lag_tables[lag_csv][gesture_code]
            lag_sec = lag_frames / LAG_FPS
            selection_rule = "6s centered on same gesture instant as Pipeline A, corrected by Kinect lag"
        else:
            lag_frames = 0
            lag_sec = 0.0
            selection_rule = "central 6s window aligned with Pipeline A (no per-trial lag metadata)"

        event_center_sec = float(row["central_trigger_sec"])
        event_window_start_sec = float(row["window_start_sec"])
        event_window_end_sec = float(row["window_end_sec"])

        video_center_sec = event_center_sec - lag_sec
        video_window_start_sec = video_center_sec - WINDOW_DURATION_SEC / 2.0
        video_window_end_sec = video_center_sec + WINDOW_DURATION_SEC / 2.0

        video_path = build_rgb_path(subject, hand, gesture_code)
        sync_path = build_aligned_sync_path(subject, hand, gesture_code)

        out_rows.append(
            {
                "sample_id": row["sample_id"],
                "subject": subject,
                "hand": hand,
                "gesture_family": row["gesture_family"],
                "gesture_code": gesture_code,
                "speed": row["speed"],
                "trial": row["trial"],
                "label": row["label"],
                "source_pipeline_a_manifest": str(DEFAULT_PIPELINE_A_MANIFEST),
                "input_master_rgb_mp4": str(video_path),
                "lag_csv": str(lag_csv),
                "lag_frames_120fps": lag_frames,
                "lag_sec": f"{lag_sec:.6f}",
                "aligned_sync_frames_csv": str(sync_path),
                "event_central_trigger_sec": f"{event_center_sec:.6f}",
                "event_window_start_sec": f"{event_window_start_sec:.6f}",
                "event_window_end_sec": f"{event_window_end_sec:.6f}",
                "video_central_trigger_sec": f"{video_center_sec:.6f}",
                "video_window_start_sec": f"{video_window_start_sec:.6f}",
                "video_window_end_sec": f"{video_window_end_sec:.6f}",
                "window_duration_sec": f"{WINDOW_DURATION_SEC:.6f}",
                "selection_rule": selection_rule,
                "input_width": 1920,
                "input_height": 1080,
                "input_fps": f"{VIDEO_FPS:.1f}",
                "crop_left": CROP_LEFT,
                "crop_top": CROP_TOP,
                "crop_right": CROP_RIGHT,
                "crop_bottom": CROP_BOTTOM,
                "output_width": CROP_WIDTH,
                "output_height": CROP_HEIGHT,
                "output_fps": f"{VIDEO_FPS:.1f}",
                "camera_view": "master",
                "modality": "rgb",
            }
        )

    return out_rows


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
        "selection": "trial1_only_master_rgb",
        "samples_total": len(rows),
        "window_duration_sec": WINDOW_DURATION_SEC,
        "input_resolution": [1920, 1080],
        "output_resolution": [CROP_WIDTH, CROP_HEIGHT],
        "output_fps": VIDEO_FPS,
        "crop_xyxy": [CROP_LEFT, CROP_TOP, CROP_RIGHT, CROP_BOTTOM],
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
    pipeline_a_rows = read_csv_rows(args.pipeline_a_manifest)
    rows = build_rows(pipeline_a_rows, args.kinect_root)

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
