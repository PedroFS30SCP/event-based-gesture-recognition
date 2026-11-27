#!/usr/bin/env python3

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2


DEFAULT_INPUT_ROOT = Path("/tmp/benchmark_outputs/event_bridge/pipeline_B/data/input/EHWGesture")
FRAMES_DIRNAME = "frames"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract 30 fps PNG frames from Pipeline B EHWGesture input videos and "
            "save them inside a frames/ subfolder for v2e input."
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help="Root folder containing input_video.mp4 files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional smoke-test limit. 0 processes every sample.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing frame_*.png and timestamps.txt outputs.",
    )
    return parser.parse_args()


def find_sample_dirs(input_root):
    return sorted(path.parent for path in input_root.rglob("input_video.mp4"))


def clear_existing_outputs(sample_dir):
    for png_path in sample_dir.glob("frame_*.png"):
        png_path.unlink()
    timestamps_path = sample_dir / "timestamps.txt"
    if timestamps_path.exists():
        timestamps_path.unlink()
    frames_dir = sample_dir / FRAMES_DIRNAME
    if frames_dir.exists():
        shutil.rmtree(frames_dir)


def extract_frames(sample_dir, overwrite):
    video_path = sample_dir / "input_video.mp4"
    metadata_path = sample_dir / "metadata.json"
    frames_dir = sample_dir / FRAMES_DIRNAME
    timestamps_path = frames_dir / "timestamps.txt"

    existing_frames = sorted(frames_dir.glob("frame_*.png")) if frames_dir.exists() else []
    if existing_frames and timestamps_path.exists() and not overwrite:
        return "skipped_existing", len(existing_frames)

    if overwrite:
        clear_existing_outputs(sample_dir)

    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    written = 0
    timestamps = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = frames_dir / f"frame_{written:06d}.png"
        ok = cv2.imwrite(str(frame_path), frame)
        if not ok:
            cap.release()
            raise RuntimeError(f"Could not write frame: {frame_path}")
        timestamps.append(written / fps)
        written += 1

    cap.release()

    if written == 0:
        raise RuntimeError(f"No frames extracted from {video_path}")

    with timestamps_path.open("w") as f:
        for ts in timestamps:
            f.write(f"{ts:.12f}\n")

    if metadata_path.exists():
        with metadata_path.open("r") as f:
            metadata = json.load(f)
        metadata["frame_extraction"] = {
            "fps": float(fps),
            "frame_count": int(written),
            "frames_dir": FRAMES_DIRNAME,
            "pattern": f"{FRAMES_DIRNAME}/frame_%06d.png",
            "timestamps_file": f"{FRAMES_DIRNAME}/timestamps.txt",
        }
        with metadata_path.open("w") as f:
            json.dump(metadata, f, indent=2)

    return "written", written


def main():
    args = parse_args()
    sample_dirs = find_sample_dirs(args.input_root)
    if args.limit > 0:
        sample_dirs = sample_dirs[: args.limit]

    written = 0
    skipped = 0
    total_frames = 0
    counts = Counter()

    for idx, sample_dir in enumerate(sample_dirs, start=1):
        print(f"[{idx}/{len(sample_dirs)}] {sample_dir.name}")
        status, frame_count = extract_frames(sample_dir, args.overwrite)
        if status == "written":
            written += 1
            total_frames += frame_count
            counts["written"] += 1
        else:
            skipped += 1
            counts["skipped_existing"] += 1

    print(f"Written samples: {written}")
    print(f"Skipped samples: {skipped}")
    print(f"Total extracted frames: {total_frames}")
    print(f"Status counts: {dict(counts)}")


if __name__ == "__main__":
    main()
