#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
PIPELINE_B_ROOT = Path(os.environ.get("EVENT_BRIDGE_EXTERNAL_ROOT", "/tmp/benchmark_outputs/event_bridge/pipeline_B/data"))
INPUT_ROOT = PIPELINE_B_ROOT / "input" / "EHWGesture"
RECON_ROOT = PIPELINE_B_ROOT / "rpg_e2vid" / "EHWGesture" / "800x400"
OUTPUT_ROOT = PIPELINE_B_ROOT / "output" / "EHWGesture" / "800x400"

WINDOW_COUNT = 8
VIDEO_FPS = 30
VIDEO_GUTTER = 24
VIDEO_HEADER = 56
VIDEO_FOOTER = 34


@dataclass(frozen=True)
class SampleSpec:
    relative_dir: str
    sample_id: str
    hand: str
    gesture_family: str


def discover_samples() -> list[SampleSpec]:
    samples = []
    for metadata_path in sorted(INPUT_ROOT.rglob("metadata.json")):
        sample_dir = metadata_path.parent
        if sample_dir.name == "no_crop":
            continue
        relative_dir = str(sample_dir.relative_to(INPUT_ROOT))
        recon_dir = RECON_ROOT / relative_dir
        if not (recon_dir / "reconstructed_video.mp4").exists():
            continue
        with metadata_path.open("r") as f:
            metadata = json.load(f)
        samples.append(
            SampleSpec(
                relative_dir=relative_dir,
                sample_id=metadata["sample_id"],
                hand=metadata["hand"],
                gesture_family=metadata["gesture_family"],
            )
        )
    return samples


SELECTED_SAMPLES = discover_samples()


def sample_paths(spec: SampleSpec) -> dict[str, Path]:
    relative_dir = Path(spec.relative_dir)
    return {
        "input_dir": INPUT_ROOT / relative_dir,
        "input_video": INPUT_ROOT / relative_dir / "input_video.mp4",
        "input_frames_dir": INPUT_ROOT / relative_dir / "frames",
        "recon_dir": RECON_ROOT / relative_dir,
        "recon_video": RECON_ROOT / relative_dir / "reconstructed_video.mp4",
        "recon_frames_dir": RECON_ROOT / relative_dir / "frames",
        "output_dir": OUTPUT_ROOT / relative_dir,
    }


def read_frame_paths(frames_dir: Path) -> list[Path]:
    return sorted(frames_dir.glob("frame_*.png"))


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(path, cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def compose_side_by_side_frame(left_bgr: np.ndarray, right_bgr: np.ndarray, left_title: str, right_title: str, footer: str) -> np.ndarray:
    height = left_bgr.shape[0]
    width = left_bgr.shape[1]
    canvas = np.full((height + VIDEO_HEADER + VIDEO_FOOTER, width * 2 + VIDEO_GUTTER, 3), 255, dtype=np.uint8)
    canvas[VIDEO_HEADER:VIDEO_HEADER + height, :width] = left_bgr
    canvas[VIDEO_HEADER:VIDEO_HEADER + height, width + VIDEO_GUTTER:] = right_bgr
    cv2.putText(canvas, left_title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(canvas, right_title, (width + VIDEO_GUTTER + 12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(canvas, footer, (12, height + VIDEO_HEADER + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2, cv2.LINE_AA)
    return canvas


def save_side_by_side_video(path: Path, left_video: Path, right_video: Path, sample_id: str) -> int:
    cap_left = cv2.VideoCapture(str(left_video))
    cap_right = cv2.VideoCapture(str(right_video))
    if not cap_left.isOpened():
        raise RuntimeError(f"Could not open {left_video}")
    if not cap_right.isOpened():
        raise RuntimeError(f"Could not open {right_video}")

    fps_left = cap_left.get(cv2.CAP_PROP_FPS) or VIDEO_FPS
    fps_right = cap_right.get(cv2.CAP_PROP_FPS) or VIDEO_FPS
    fps = int(round(min(fps_left, fps_right)))
    count_left = int(cap_left.get(cv2.CAP_PROP_FRAME_COUNT))
    count_right = int(cap_right.get(cv2.CAP_PROP_FRAME_COUNT))
    shared_count = min(count_left, count_right)

    ret_l, frame_l = cap_left.read()
    ret_r, frame_r = cap_right.read()
    if not ret_l or not ret_r:
        cap_left.release()
        cap_right.release()
        raise RuntimeError(f"Could not read first frames for {sample_id}")

    frame_height = frame_l.shape[0] + VIDEO_HEADER + VIDEO_FOOTER
    frame_width = frame_l.shape[1] * 2 + VIDEO_GUTTER
    raw_path = path.with_name(path.stem + "_raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height))
    if not writer.isOpened():
        cap_left.release()
        cap_right.release()
        raise RuntimeError(f"Could not open video writer for {path}")

    try:
        for index in range(shared_count):
            if index > 0:
                ret_l, frame_l = cap_left.read()
                ret_r, frame_r = cap_right.read()
                if not ret_l or not ret_r:
                    break
            footer = f"{sample_id} | t={index / fps:.2f}s | input frame={index} | recon frame={index}"
            writer.write(
                compose_side_by_side_frame(
                    frame_l,
                    frame_r,
                    "Input RGB clip",
                    "E2VID reconstruction",
                    footer,
                )
            )
    finally:
        writer.release()
        cap_left.release()
        cap_right.release()

    ffmpeg_command = [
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
        str(path),
    ]
    completed = subprocess.run(ffmpeg_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed while creating {path}: {completed.stdout}")
    if raw_path.exists():
        raw_path.unlink()
    return shared_count


def choose_indices(count: int, window_count: int = WINDOW_COUNT) -> list[int]:
    if count <= 1:
        return [0] * window_count
    indices = np.linspace(0, count - 1, window_count)
    return [int(round(x)) for x in indices]


def make_strip(frame_paths: list[Path], indices: list[int]) -> np.ndarray:
    thumbs = [read_image(frame_paths[idx]) for idx in indices]
    return np.concatenate(thumbs, axis=1)


def save_preview_figure(path: Path, input_img: np.ndarray, recon_img: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    axes[0].imshow(cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Input RGB frame")
    axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(recon_img, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Reconstructed frame")
    axes[1].axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_window_strip_figure(path: Path, input_strip: np.ndarray, recon_strip: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(18, 6), constrained_layout=True)
    axes[0].imshow(cv2.cvtColor(input_strip, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Input RGB clip | 8 equally spaced frames")
    axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(recon_strip, cv2.COLOR_BGR2RGB))
    axes[1].set_title("E2VID reconstruction | same normalized positions")
    axes[1].axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_difference_figure(path: Path, input_img: np.ndarray, recon_img: np.ndarray) -> float:
    input_gray = cv2.cvtColor(input_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    recon_gray = cv2.cvtColor(recon_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = np.abs(input_gray - recon_gray)
    mae = float(diff.mean())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    axes[0].imshow(input_gray, cmap="gray")
    axes[0].set_title("Input grayscale")
    axes[0].axis("off")
    axes[1].imshow(recon_gray, cmap="gray")
    axes[1].set_title("Reconstruction grayscale")
    axes[1].axis("off")
    im = axes[2].imshow(diff, cmap="magma")
    axes[2].set_title(f"Absolute difference | MAE={mae:.2f}")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return mae


def export_sample(spec: SampleSpec) -> dict[str, float]:
    paths = sample_paths(spec)
    output_dir = paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    input_frame_paths = read_frame_paths(paths["input_frames_dir"])
    recon_frame_paths = read_frame_paths(paths["recon_frames_dir"])
    if not input_frame_paths or not recon_frame_paths:
        raise RuntimeError(f"Missing frames for {spec.sample_id}")

    shared_count = min(len(input_frame_paths), len(recon_frame_paths))
    center_idx = shared_count // 2

    input_preview = read_image(input_frame_paths[center_idx])
    recon_preview = read_image(recon_frame_paths[center_idx])
    save_preview_figure(output_dir / "preview_side_by_side.png", input_preview, recon_preview)

    indices = choose_indices(shared_count)
    input_strip = make_strip(input_frame_paths, indices)
    recon_strip = make_strip(recon_frame_paths, indices)
    save_window_strip_figure(output_dir / "temporal_window_strip.png", input_strip, recon_strip)

    diff_mae = save_difference_figure(output_dir / "frame_difference.png", input_preview, recon_preview)

    shared_video_frames = save_side_by_side_video(
        output_dir / "side_by_side_input_vs_reconstruction.mp4",
        paths["input_video"],
        paths["recon_video"],
        spec.sample_id,
    )

    metrics = {
        "sample_id": spec.sample_id,
        "hand": spec.hand,
        "gesture_family": spec.gesture_family,
        "input_frame_count": int(len(input_frame_paths)),
        "reconstructed_frame_count": int(len(recon_frame_paths)),
        "shared_frame_count": int(shared_count),
        "shared_video_frames": int(shared_video_frames),
        "mid_frame_mae": float(diff_mae),
    }
    with (output_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def export_all_samples() -> pd.DataFrame:
    rows = [export_sample(spec) for spec in SELECTED_SAMPLES]
    df = pd.DataFrame(rows).sort_values(["hand", "gesture_family", "sample_id"]).reset_index(drop=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_ROOT / "overview_metrics.csv", index=False)
    return df


if __name__ == "__main__":
    df = export_all_samples()
    print(df.to_string(index=False))
