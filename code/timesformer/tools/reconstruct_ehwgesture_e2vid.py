#!/usr/bin/env python3
"""Reconstruct EHWGesture event recordings with E2VID and resize the resulting frames."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
E2VID_ROOT = PACKAGE_ROOT / "code" / "e2vid"
SPLIT_GENERATOR_ROOT = PACKAGE_ROOT / "code" / "ehwgesture"
sys.path.insert(0, str(SPLIT_GENERATOR_ROOT))
from build_ehwgesture_split_lists import canonical_sample_id  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ehw-root", type=Path, required=True,
                        help="External EHWGesture root containing DataEvent.")
    parser.add_argument("--split-root", type=Path, required=True,
                        help="Directory containing generated train/val/test recording lists.")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="External output root for resized E2VID frame folders.")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="External E2VID lightweight checkpoint.")
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test", "all"),
                        default=("all",))
    parser.add_argument("--python", default=sys.executable,
                        help="Python executable for the E2VID environment.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-per-split", type=int, default=0,
                        help="Optional limit for a small external pilot. Zero processes every recording.")
    return parser.parse_args()


def read_ids(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def index_recordings(data_root):
    indexed = {}
    for path in sorted(data_root.rglob("*.aedat4")):
        sample_id = canonical_sample_id(path, data_root)
        if sample_id in indexed:
            raise RuntimeError("Duplicate EHWGesture recording ID: {}".format(sample_id))
        indexed[sample_id] = path
    return indexed


def output_dir_for(output_root, sample_id):
    subject, hand, _ = sample_id.split("_", 2)
    hand_dir = "Left" if hand.upper() == "LEFT" else "Right"
    return output_root / subject / hand_dir / sample_id


def has_complete_frames(path):
    timestamps = path / "timestamps.txt"
    if not path.is_dir() or not timestamps.is_file():
        return False
    frames = list(path.glob("frame_*.png"))
    count = sum(1 for line in timestamps.read_text().splitlines() if line.strip())
    return bool(frames) and len(frames) == count


def reconstruct_one(source_path, sample_id, output_dir, args):
    with tempfile.TemporaryDirectory(prefix="ehw_e2vid_") as temp_name:
        temp_root = Path(temp_name)
        event_text = temp_root / "events.txt"
        reconstruction_root = temp_root / "reconstruction"
        subprocess.run(
            [
                args.python,
                str(E2VID_ROOT / "scripts" / "aedat_to_e2vid.py"),
                "--input", str(source_path),
                "--output", str(event_text),
                "--sensor-width", "320",
                "--sensor-height", "240",
                "--time_unit", "auto",
            ],
            check=True,
        )
        subprocess.run(
            [
                args.python,
                str(E2VID_ROOT / "run_reconstruction.py"),
                "--path_to_model", str(args.checkpoint),
                "--input_file", str(event_text),
                "--output_folder", str(reconstruction_root),
                "--dataset_name", sample_id,
                "--fixed_duration", "--window_duration", "33.33",
                "--auto_hdr",
            ],
            check=True,
        )
        generated = reconstruction_root / sample_id
        source_frames = sorted(generated.glob("frame_*.png"))
        timestamps = generated / "timestamps.txt"
        if not source_frames or not timestamps.is_file():
            raise RuntimeError("E2VID did not produce timestamped frames for {}".format(sample_id))
        timestamp_rows = [line for line in timestamps.read_text().splitlines() if line.strip()]
        if len(timestamp_rows) != len(source_frames):
            raise RuntimeError("E2VID frame/timestamp count differs for {}".format(sample_id))

        output_dir.mkdir(parents=True, exist_ok=True)
        for frame_path in source_frames:
            image = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise RuntimeError("Could not read reconstructed frame: {}".format(frame_path))
            resized = cv2.resize(image, (args.width, args.height), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(output_dir / frame_path.name), resized):
                raise RuntimeError("Could not write resized frame: {}".format(frame_path.name))
        shutil.copy2(timestamps, output_dir / "timestamps.txt")


def main():
    args = parse_args()
    if args.width <= 0 or args.height <= 0:
        raise ValueError("Output dimensions must be positive")
    if args.limit_per_split < 0:
        raise ValueError("--limit-per-split must be zero or positive")
    package_real = PACKAGE_ROOT.resolve()
    output_real = args.output_root.resolve()
    if output_real == package_real or package_real in output_real.parents:
        raise ValueError("Output root must be outside the source package")
    if not args.checkpoint.is_file():
        raise FileNotFoundError("E2VID checkpoint not found: {}".format(args.checkpoint))

    data_root = args.ehw_root / "DataEvent"
    if not data_root.is_dir():
        raise FileNotFoundError("DataEvent directory not found: {}".format(data_root))
    recordings = index_recordings(data_root)
    if not recordings:
        raise RuntimeError("No .aedat4 recordings found below {}".format(data_root))

    splits = ("train", "val", "test") if "all" in args.splits else args.splits
    for split in splits:
        sample_ids = read_ids(args.split_root / "trials_to_{}.txt".format(split))
        if args.limit_per_split:
            sample_ids = sample_ids[:args.limit_per_split]
        print("{}: {} recordings".format(split, len(sample_ids)), flush=True)
        for index, sample_id in enumerate(sample_ids, start=1):
            source_path = recordings.get(sample_id)
            if source_path is None:
                raise FileNotFoundError("Recording {} was not found below {}".format(sample_id, data_root))
            target = output_dir_for(args.output_root, sample_id)
            if has_complete_frames(target) and not args.overwrite:
                print("[{}/{}] existing {}".format(index, len(sample_ids), sample_id), flush=True)
                continue
            if target.exists():
                shutil.rmtree(target)
            print("[{}/{}] E2VID {}".format(index, len(sample_ids), sample_id), flush=True)
            reconstruct_one(source_path, sample_id, target, args)
    print("Resized E2VID frames written under: {}".format(args.output_root))


if __name__ == "__main__":
    main()
