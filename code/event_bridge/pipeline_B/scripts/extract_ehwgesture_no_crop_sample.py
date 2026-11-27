#!/usr/bin/env python3

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2


WINDOW_DURATION_SEC = 6.0
EXPECTED_FRAMES = int(round(WINDOW_DURATION_SEC * 30.0))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract a no-crop 6-second master RGB sample for Pipeline B, reusing "
            "the same lag-corrected window already defined in an existing sample metadata.json."
        )
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="Existing metadata.json from the cropped Pipeline B sample.",
    )
    parser.add_argument(
        "--output-subdir",
        default="no_crop",
        help="Name of the child folder created under the sample directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the target output folder if it already exists.",
    )
    return parser.parse_args()


def clamp_window(start_sec, end_sec, duration_sec):
    duration = end_sec - start_sec
    start = max(0.0, start_sec)
    end = min(duration_sec, end_sec)
    if end - start < duration:
        if start <= 0.0:
            end = min(duration_sec, duration)
        elif end >= duration_sec:
            start = max(0.0, duration_sec - duration)
    return start, end


def transcode_mp4_for_notebook(raw_path, final_path):
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(raw_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(final_path),
    ]
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    with args.metadata.open("r") as f:
        metadata = json.load(f)

    sample_dir = args.metadata.parent
    out_dir = sample_dir / args.output_subdir
    out_video = out_dir / "input_video.mp4"
    raw_video = out_dir / "input_video_raw.mp4"
    out_metadata = out_dir / "metadata.json"

    if out_dir.exists():
        if not args.overwrite:
            raise RuntimeError(f"Output folder already exists: {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = Path(metadata["source_master_rgb_mp4"])
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {src}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration_sec = total_frames / source_fps if source_fps > 0 else 0.0

    requested_start_sec = float(metadata["requested_window_start_sec"])
    requested_end_sec = float(metadata["requested_window_end_sec"])
    actual_start_sec, actual_end_sec = clamp_window(
        requested_start_sec,
        requested_end_sec,
        video_duration_sec,
    )

    start_frame = max(0, int(round(actual_start_sec * source_fps)))
    frames_to_write = min(EXPECTED_FRAMES, max(0, total_frames - start_frame))
    if frames_to_write <= 0:
        raise RuntimeError(f"No frames available for {metadata['sample_id']}")

    actual_end_sec = actual_start_sec + (frames_to_write / source_fps)
    width = int(metadata["input_width"])
    height = int(metadata["input_height"])

    writer = cv2.VideoWriter(
        str(raw_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        source_fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output writer: {out_video}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    written_frames = 0
    while written_frames < frames_to_write:
        ret, frame = cap.read()
        if not ret:
            break
        if frame.shape[1] != width or frame.shape[0] != height:
            cap.release()
            writer.release()
            raise RuntimeError(
                f"Unexpected full-frame shape for {metadata['sample_id']}: {frame.shape}"
            )
        writer.write(frame)
        written_frames += 1

    cap.release()
    writer.release()

    if written_frames == 0:
        raise RuntimeError(f"No frames written for {metadata['sample_id']}")

    transcode_mp4_for_notebook(raw_video, out_video)
    if raw_video.exists():
        raw_video.unlink()

    out_meta = dict(metadata)
    out_meta["pipeline_variant"] = "B_no_crop"
    out_meta["actual_window_start_sec"] = float(actual_start_sec)
    out_meta["actual_window_end_sec"] = float(actual_end_sec)
    out_meta["window_duration_sec"] = float(actual_end_sec - actual_start_sec)
    out_meta["output_frame_count"] = int(written_frames)
    out_meta["output_width"] = int(width)
    out_meta["output_height"] = int(height)
    out_meta["crop_left"] = None
    out_meta["crop_top"] = None
    out_meta["crop_right"] = None
    out_meta["crop_bottom"] = None
    out_meta["selection_rule"] = (
        metadata["selection_rule"] + "; no spatial crop applied, original RGB frame preserved"
    )
    with out_metadata.open("w") as f:
        json.dump(out_meta, f, indent=2)

    print(f"Wrote {out_video}")


if __name__ == "__main__":
    main()
