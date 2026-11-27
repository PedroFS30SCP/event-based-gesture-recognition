#!/usr/bin/env python3

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np


DEFAULT_INPUT_ROOT = Path(
    "/tmp/benchmark_outputs/event_bridge/pipeline_B/data/v2e/without_checkpoint/EHWGesture/800x400"
)
DEFAULT_OUTPUT_ROOT = Path("/tmp/benchmark_outputs/event_bridge/pipeline_B/data/rpg_e2vid/EHWGesture/800x400")
DEFAULT_RPG_E2VID_ROOT = Path(__file__).resolve().parents[4] / "code" / "e2vid"
DEFAULT_MODEL = Path(os.environ["E2VID_CHECKPOINT"]) if os.environ.get("E2VID_CHECKPOINT") else None
FRAMES_DIRNAME = "frames"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run RPG_E2VID reconstruction for EHWGesture Pipeline B synthetic events."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help="Root containing Pipeline B synthetic_events.h5 samples.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root where reconstructed frames will be written.",
    )
    parser.add_argument(
        "--rpg-e2vid-root",
        type=Path,
        default=DEFAULT_RPG_E2VID_ROOT,
        help="Path to the RPG_E2VID repository.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        required=DEFAULT_MODEL is None,
        help="Path to E2VID checkpoint. Set E2VID_CHECKPOINT or pass this option.",
    )
    parser.add_argument(
        "--sample-id",
        action="append",
        default=[],
        help="Optional sample id to process. Can be passed more than once.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional smoke-test limit. 0 processes all selected samples.",
    )
    parser.add_argument(
        "--fixed-duration-ms",
        type=float,
        default=33.33,
        help="Fixed E2VID event-window duration in milliseconds.",
    )
    parser.add_argument(
        "--fallback-fixed-size",
        action="store_true",
        default=True,
        help="If fixed-duration mode fails, retry with fixed-size event windows.",
    )
    parser.add_argument(
        "--num-events-per-pixel",
        type=float,
        default=0.35,
        help="E2VID num_events_per_pixel used for fixed-size fallback mode.",
    )
    parser.add_argument(
        "--no-auto-hdr",
        action="store_true",
        help="Disable E2VID auto HDR.",
    )
    parser.add_argument(
        "--keep-event-txt",
        action="store_true",
        help="Keep the temporary E2VID events.txt file in each output folder.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing reconstruction folders.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python executable used to run RPG_E2VID.",
    )
    return parser.parse_args()


def iter_samples(input_root):
    for events_h5 in sorted(input_root.rglob("synthetic_events.h5")):
        sample_dir = events_h5.parent
        metadata_path = sample_dir / "metadata.json"
        if not metadata_path.exists():
            raise RuntimeError(f"Missing metadata.json next to {events_h5}")
        with metadata_path.open("r") as f:
            metadata = json.load(f)
        yield sample_dir, events_h5, metadata


def output_dir_for(output_root, sample_dir, input_root):
    return output_root / sample_dir.relative_to(input_root)


def is_done(output_dir):
    frames_dir = output_dir / FRAMES_DIRNAME
    timestamps = frames_dir / "timestamps.txt"
    if not timestamps.exists():
        return False
    return any(frames_dir.glob("frame_*.png"))


def raw_reconstruction_done(output_dir):
    if (output_dir / "timestamps.txt").exists() and any(output_dir.glob("frame_*.png")):
        return True
    return is_done(output_dir)


def write_e2vid_txt(events_h5, metadata, txt_path):
    with h5py.File(events_h5, "r") as h5:
        events = h5["events"][:]

    if events.shape[1] != 4:
        raise RuntimeError(f"Unexpected events shape in {events_h5}: {events.shape}")

    t_sec = events[:, 0].astype(np.float64) / 1e6
    x = events[:, 1].astype(np.int64)
    y = events[:, 2].astype(np.int64)
    p = events[:, 3].astype(np.int64)
    width = int(metadata["output_width"])
    height = int(metadata["output_height"])

    with txt_path.open("w") as f:
        f.write(f"{width} {height}\n")
        data = np.column_stack((t_sec, x, y, p))
        np.savetxt(f, data, fmt=["%.12f", "%d", "%d", "%d"], delimiter=" ")


def copy_reconstruction(src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for path in src_dir.iterdir():
        target = dst_dir / path.name
        if path.is_dir():
            if target.exists():
                shutil.rmtree(str(target))
            shutil.copytree(str(path), str(target))
        else:
            shutil.copy2(str(path), str(target))


def reorganize_reconstruction_output(output_dir):
    frames_dir = output_dir / FRAMES_DIRNAME
    frames_dir.mkdir(parents=True, exist_ok=True)

    for frame_path in sorted(output_dir.glob("frame_*.png")):
        target = frames_dir / frame_path.name
        if target.exists():
            target.unlink()
        shutil.move(str(frame_path), str(target))

    timestamps_src = output_dir / "timestamps.txt"
    if timestamps_src.exists():
        timestamps_dst = frames_dir / "timestamps.txt"
        if timestamps_dst.exists():
            timestamps_dst.unlink()
        shutil.move(str(timestamps_src), str(timestamps_dst))


def create_reconstructed_video(output_dir):
    frames_dir = output_dir / FRAMES_DIRNAME
    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        raise RuntimeError(f"No frame_*.png found in {frames_dir}")

    timestamps_path = frames_dir / "timestamps.txt"
    video_path = output_dir / "reconstructed_video.mp4"
    if timestamps_path.exists():
        timestamps = np.loadtxt(str(timestamps_path), dtype=np.float64)
        timestamps = np.atleast_1d(timestamps).astype(np.float64)
        if timestamps.size != len(frame_paths):
            raise RuntimeError(
                f"Timestamps/frame count mismatch in {frames_dir}: "
                f"{timestamps.size} timestamps vs {len(frame_paths)} frames"
            )

        start_t = float(timestamps[0])
        end_t = float(timestamps[-1])
        target_fps = 30.0
        total_frames = max(1, int(round((end_t - start_t) * target_fps)) + 1)

        staged_dir = output_dir / "_video_staging"
        if staged_dir.exists():
            shutil.rmtree(str(staged_dir))
        staged_dir.mkdir(parents=True, exist_ok=True)

        src_idx = 0
        for out_idx in range(total_frames):
            target_t = start_t + (out_idx / target_fps)
            while src_idx + 1 < len(timestamps) and timestamps[src_idx + 1] <= target_t:
                src_idx += 1
            target_path = staged_dir / f"frame_{out_idx:06d}.png"
            shutil.copy2(str(frame_paths[src_idx]), str(target_path))

        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "30",
            "-pattern_type",
            "glob",
            "-i",
            str(staged_dir / "frame_*.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
    else:
        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "30",
            "-pattern_type",
            "glob",
            "-i",
            str(frames_dir / "frame_*.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    staged_dir = output_dir / "_video_staging"
    if staged_dir.exists():
        shutil.rmtree(str(staged_dir))
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed while creating {video_path}: {completed.stdout}")


def build_command(args, events_txt, recon_parent, dataset_name, fixed_duration=True):
    command = [
        str(args.python),
        "run_reconstruction.py",
        "-c",
        str(args.model.resolve()),
        "-i",
        str(events_txt),
        "--output_folder",
        str(recon_parent),
        "--dataset_name",
        dataset_name,
    ]
    if fixed_duration:
        command.extend(
            [
                "--fixed_duration",
                "-T",
                f"{args.fixed_duration_ms:.6f}",
            ]
        )
    else:
        command.extend(
            [
                "--num_events_per_pixel",
                f"{args.num_events_per_pixel:.6f}",
            ]
        )
    if not args.no_auto_hdr:
        command.append("--auto_hdr")
    return command


def run_one(args, sample_dir, events_h5, metadata):
    final_out = output_dir_for(args.output_root, sample_dir, args.input_root)
    if is_done(final_out) and not args.overwrite:
        return "skipped_existing"

    if final_out.exists() and args.overwrite:
        shutil.rmtree(str(final_out))

    with tempfile.TemporaryDirectory(prefix="event_bridge_e2vid_ehw_b_") as tmp:
        tmp_dir = Path(tmp)
        events_txt = tmp_dir / "events.txt"
        recon_parent = tmp_dir / "reconstruction"
        dataset_name = metadata["sample_id"]
        temp_recon_dir = recon_parent / dataset_name

        write_e2vid_txt(events_h5, metadata, events_txt)

        attempts = [
            ("fixed_duration", build_command(args, events_txt, recon_parent, dataset_name, fixed_duration=True))
        ]
        if args.fallback_fixed_size:
            attempts.append(
                (
                    "fixed_size_fallback",
                    build_command(args, events_txt, recon_parent, dataset_name, fixed_duration=False),
                )
            )

        log_chunks = []
        completed = None
        command = None
        mode_used = None
        for mode_name, attempt_command in attempts:
            try:
                attempt_completed = subprocess.run(
                    attempt_command,
                    cwd=str(args.rpg_e2vid_root),
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                log_chunks.append(f"=== Attempt: {mode_name} ===\n")
                log_chunks.append(attempt_completed.stdout)
            except Exception as exc:
                attempt_completed = None
                log_chunks.append(f"=== Attempt: {mode_name} ===\n")
                log_chunks.append(f"Failed to launch RPG_E2VID: {exc}\n")

            if (
                attempt_completed is not None
                and attempt_completed.returncode == 0
                and raw_reconstruction_done(temp_recon_dir)
            ):
                completed = attempt_completed
                command = attempt_command
                mode_used = mode_name
                break

            if temp_recon_dir.exists():
                shutil.rmtree(str(temp_recon_dir))

        final_out.mkdir(parents=True, exist_ok=True)
        (final_out / "e2vid_stdout.log").write_text("".join(log_chunks))

        if completed is None or command is None or mode_used is None:
            raise RuntimeError(
                f"E2VID failed for {metadata['sample_id']}. See {final_out / 'e2vid_stdout.log'}"
            )

        copy_reconstruction(temp_recon_dir, final_out)
        reorganize_reconstruction_output(final_out)
        create_reconstructed_video(final_out)
        if args.keep_event_txt:
            shutil.copy2(str(events_txt), str(final_out / "events.txt"))

    recon_metadata = {
        "dataset": "EHWGesture",
        "pipeline": "B",
        "sample_id": metadata["sample_id"],
        "source_v2e_dir": str(sample_dir),
        "source_synthetic_events_h5": str(events_h5),
        "source_resolution": {
            "width": int(metadata["output_width"]),
            "height": int(metadata["output_height"]),
        },
        "rpg_e2vid_root": str(args.rpg_e2vid_root),
        "model": str(args.model),
        "fixed_duration_ms": args.fixed_duration_ms,
        "fallback_fixed_size": bool(args.fallback_fixed_size),
        "num_events_per_pixel": args.num_events_per_pixel,
        "mode_used": mode_used,
        "auto_hdr": not args.no_auto_hdr,
        "frame_count": len(list((final_out / FRAMES_DIRNAME).glob("frame_*.png"))),
        "frames_dir": FRAMES_DIRNAME,
        "frame_pattern": f"{FRAMES_DIRNAME}/frame_*.png",
        "timestamps_file": f"{FRAMES_DIRNAME}/timestamps.txt",
        "reconstructed_video": str(final_out / "reconstructed_video.mp4"),
        "command": command,
    }
    with (final_out / "metadata.json").open("w") as f:
        json.dump(recon_metadata, f, indent=2)

    return "written"


def main():
    args = parse_args()
    selected_ids = set(args.sample_id)
    samples = []
    for sample_dir, events_h5, metadata in iter_samples(args.input_root):
        if selected_ids and metadata["sample_id"] not in selected_ids:
            continue
        samples.append((sample_dir, events_h5, metadata))

    if args.limit > 0:
        samples = samples[: args.limit]
    if not samples:
        raise RuntimeError("No samples selected")

    written = 0
    skipped = 0
    for index, (sample_dir, events_h5, metadata) in enumerate(samples, start=1):
        print(f"[{index}/{len(samples)}] {metadata['sample_id']}", flush=True)
        status = run_one(args, sample_dir, events_h5, metadata)
        if status == "written":
            written += 1
        else:
            skipped += 1

    print(f"Written reconstructions: {written}")
    print(f"Skipped reconstructions: {skipped}")
    print(f"Output root: {args.output_root}")


if __name__ == "__main__":
    main()
