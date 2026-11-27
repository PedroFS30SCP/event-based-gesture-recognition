#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-event_bridge")

import cv2
import dv_processing as dv
import h5py
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
PIPELINE_A_ROOT = Path(os.environ.get("EVENT_BRIDGE_EXTERNAL_ROOT", "/tmp/benchmark_outputs/event_bridge/pipeline_A/data"))
INPUT_ROOT = PIPELINE_A_ROOT / "input" / "DVS128"
E2VID_ROOT = PIPELINE_A_ROOT / "rpg_e2vid" / "DVS128"
V2E_ROOT = PIPELINE_A_ROOT / "v2e" / "without_checkpoint" / "DVS128"
DV_OUTPUT_ROOT = PIPELINE_A_ROOT / "output" / "DVS128" / "user01_label01_hand_clapping"

RESOLUTION = (128, 128)
WINDOW_COUNT = 8
RATE_BIN_COUNT = 60
VIDEO_FPS = 24
VIDEO_SCALE = 4
VIDEO_GUTTER = 24
VIDEO_HEADER = 56
VIDEO_FOOTER = 34


@dataclass(frozen=True)
class SampleSpec:
    condition: str
    sample_id: str


SELECTED_SAMPLES = [
    SampleSpec("fluorescent", "user01_fluorescent_label01_hand_clapping"),
    SampleSpec("fluorescent_led", "user01_fluorescent_led_label01_hand_clapping"),
    SampleSpec("lab", "user01_lab_label01_hand_clapping"),
    SampleSpec("led", "user01_led_label01_hand_clapping"),
    SampleSpec("natural", "user01_natural_label01_hand_clapping"),
]


def sample_paths(spec: SampleSpec) -> dict[str, Path]:
    subject = "user01"
    return {
        "original_h5": INPUT_ROOT / spec.condition / subject / spec.sample_id / "events.h5",
        "e2vid_dir": E2VID_ROOT / spec.condition / subject / spec.sample_id,
        "synthetic_h5": V2E_ROOT / spec.condition / subject / spec.sample_id / "synthetic_events.h5",
        "output_dir": DV_OUTPUT_ROOT / spec.condition / spec.sample_id,
    }


def load_original_events(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        events = np.column_stack(
            [
                h5["t_us"][:],
                h5["x"][:],
                h5["y"][:],
                h5["p"][:],
            ]
        )
    return events.astype(np.int64, copy=False)


def load_synthetic_events(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        events = h5["events"][:]
    return events.astype(np.int64, copy=False)


def events_to_store(events: np.ndarray) -> dv.EventStore:
    store = dv.EventStore()
    for t_us, x, y, p in events:
        store.push_back(int(t_us), int(x), int(y), bool(p))
    return store


def slice_events(events: np.ndarray, start_us: int, end_us: int) -> np.ndarray:
    mask = (events[:, 0] >= start_us) & (events[:, 0] < end_us)
    return events[mask]


def render_event_preview(events: np.ndarray) -> np.ndarray:
    store = events_to_store(events)
    visualizer = dv.visualization.EventVisualizer(RESOLUTION)
    return visualizer.generateImage(store)


def render_accumulated_frame(events: np.ndarray) -> np.ndarray:
    store = events_to_store(events)
    accumulator = dv.EdgeMapAccumulator(RESOLUTION, contribution=0.20, ignorePolarity=False)
    accumulator.accept(store)
    return accumulator.generateFrame().image


def event_density_map(events: np.ndarray) -> np.ndarray:
    density = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.float32)
    xs = events[:, 1].astype(np.intp, copy=False)
    ys = events[:, 2].astype(np.intp, copy=False)
    np.add.at(density, (ys, xs), 1.0)
    return density


def normalized_density(density: np.ndarray) -> np.ndarray:
    total = float(density.sum())
    if total == 0.0:
        return density.copy()
    return density / total


def activity_mask(density: np.ndarray) -> np.ndarray:
    return density > 0


def shared_duration_us(original: np.ndarray, synthetic: np.ndarray) -> int:
    original_duration = int(original[-1, 0] - original[0, 0])
    synthetic_duration = int(synthetic[-1, 0] - synthetic[0, 0])
    return min(original_duration, synthetic_duration)


def event_rate_curve(events: np.ndarray, start_us: int, duration_us: int, bin_count: int = RATE_BIN_COUNT):
    end_us = start_us + duration_us
    clipped = slice_events(events, start_us, end_us)
    if clipped.size == 0:
        edges = np.linspace(0, duration_us / 1e6, bin_count + 1)
        return edges[:-1], np.zeros(bin_count, dtype=np.float32)
    rel_sec = (clipped[:, 0] - start_us) / 1e6
    counts, edges = np.histogram(rel_sec, bins=bin_count, range=(0, duration_us / 1e6))
    rates = counts.astype(np.float32) / ((duration_us / 1e6) / bin_count)
    return edges[:-1], rates


def temporal_windows(events: np.ndarray, start_us: int, duration_us: int, count: int = WINDOW_COUNT) -> list[np.ndarray]:
    edges = np.linspace(start_us, start_us + duration_us, count + 1, dtype=np.int64)
    return [slice_events(events, int(edges[i]), int(edges[i + 1])) for i in range(count)]


def make_window_strip(events: np.ndarray, start_us: int, duration_us: int) -> np.ndarray:
    windows = temporal_windows(events, start_us, duration_us)
    thumbs = []
    for window in windows:
        if len(window) == 0:
            thumbs.append(np.full((RESOLUTION[1], RESOLUTION[0], 3), 255, dtype=np.uint8))
        else:
            thumbs.append(render_event_preview(window))
    return np.concatenate(thumbs, axis=1)


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(path, image)


def blank_event_image() -> np.ndarray:
    return np.full((RESOLUTION[1], RESOLUTION[0], 3), 255, dtype=np.uint8)


def render_event_preview_or_blank(events: np.ndarray) -> np.ndarray:
    if len(events) == 0:
        return blank_event_image()
    return render_event_preview(events)


def upscale_event_image(image: np.ndarray, scale: int = VIDEO_SCALE) -> np.ndarray:
    return cv2.resize(
        image,
        (image.shape[1] * scale, image.shape[0] * scale),
        interpolation=cv2.INTER_NEAREST,
    )


def compose_side_by_side_frame(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    left_title: str,
    right_title: str,
    footer: str,
) -> np.ndarray:
    left_bgr = upscale_event_image(left_bgr)
    right_bgr = upscale_event_image(right_bgr)

    height = left_bgr.shape[0]
    width = left_bgr.shape[1]
    canvas = np.full(
        (height + VIDEO_HEADER + VIDEO_FOOTER, width * 2 + VIDEO_GUTTER, 3),
        255,
        dtype=np.uint8,
    )
    canvas[VIDEO_HEADER:VIDEO_HEADER + height, :width] = left_bgr
    canvas[VIDEO_HEADER:VIDEO_HEADER + height, width + VIDEO_GUTTER:] = right_bgr

    cv2.putText(canvas, left_title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        right_title,
        (width + VIDEO_GUTTER + 12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        footer,
        (12, height + VIDEO_HEADER + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (60, 60, 60),
        2,
        cv2.LINE_AA,
    )
    return canvas


def save_side_by_side_video(
    path: Path,
    original: np.ndarray,
    synthetic: np.ndarray,
    condition: str,
    fps: int = VIDEO_FPS,
) -> None:
    start_us = int(max(original[0, 0], synthetic[0, 0]))
    duration_us = shared_duration_us(original, synthetic)
    frame_step_us = max(1, int(round(1_000_000 / fps)))
    frame_count = max(1, int(np.ceil(duration_us / frame_step_us)))

    scaled_height = RESOLUTION[1] * VIDEO_SCALE
    scaled_width = RESOLUTION[0] * VIDEO_SCALE
    frame_height = scaled_height + VIDEO_HEADER + VIDEO_FOOTER
    frame_width = scaled_width * 2 + VIDEO_GUTTER
    raw_path = path.with_name(path.stem + "_raw.mp4")
    writer = cv2.VideoWriter(
        str(raw_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")

    try:
        for index in range(frame_count):
            frame_start = start_us + index * frame_step_us
            frame_end = min(start_us + duration_us, frame_start + frame_step_us)
            original_slice = slice_events(original, frame_start, frame_end)
            synthetic_slice = slice_events(synthetic, frame_start, frame_end)
            original_img = render_event_preview_or_blank(original_slice)
            synthetic_img = render_event_preview_or_blank(synthetic_slice)
            footer = (
                f"{condition} | t={((frame_start - start_us) / 1e6):.2f}s"
                f" | original={len(original_slice)} ev"
                f" | synthetic={len(synthetic_slice)} ev"
            )
            frame = compose_side_by_side_frame(
                original_img,
                synthetic_img,
                "Original events",
                "Regenerated events",
                footer,
            )
            writer.write(frame)
    finally:
        writer.release()

    ffmpeg_command = [
        "ffmpeg",
        "-y",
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
    completed = subprocess.run(
        ffmpeg_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed while encoding browser-compatible video for {path}")
    if raw_path.exists():
        raw_path.unlink()


def save_density_figure(path: Path, original: np.ndarray, synthetic: np.ndarray) -> None:
    original_n = normalized_density(original)
    synthetic_n = normalized_density(synthetic)
    diff = np.abs(original_n - synthetic_n)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, title, img in [
        (axes[0], "Original Density", np.log1p(original)),
        (axes[1], "Regenerated Density", np.log1p(synthetic)),
        (axes[2], "Absolute Difference", diff),
    ]:
        im = ax.imshow(img, cmap="viridis")
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_rate_figure(path: Path, original: np.ndarray, synthetic: np.ndarray) -> None:
    start_us = int(max(original[0, 0], synthetic[0, 0]))
    duration_us = shared_duration_us(original, synthetic)
    x_orig, y_orig = event_rate_curve(original, start_us, duration_us)
    x_syn, y_syn = event_rate_curve(synthetic, start_us, duration_us)

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(x_orig, y_orig, label="Original events.h5", linewidth=2)
    ax.plot(x_syn, y_syn, label="Regenerated synthetic_events.h5", linewidth=2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Events / s")
    ax.set_title("Event rate over shared duration")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_preview_figure(path: Path, original_img: np.ndarray, synthetic_img: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
    axes[0].imshow(original_img[:, :, ::-1])
    axes[0].set_title("Original gesture events")
    axes[0].axis("off")
    axes[1].imshow(synthetic_img[:, :, ::-1])
    axes[1].set_title("Regenerated synthetic events")
    axes[1].axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_window_strip_figure(path: Path, original_strip: np.ndarray, synthetic_strip: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 4), constrained_layout=True)
    axes[0].imshow(original_strip[:, :, ::-1])
    axes[0].set_title("Original events | 8 equal temporal windows")
    axes[0].axis("off")
    axes[1].imshow(synthetic_strip[:, :, ::-1])
    axes[1].set_title("Regenerated events | same 8 equal temporal windows")
    axes[1].axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compute_metrics(original: np.ndarray, synthetic: np.ndarray) -> dict[str, float]:
    original_density = event_density_map(original)
    synthetic_density = event_density_map(synthetic)
    original_n = normalized_density(original_density)
    synthetic_n = normalized_density(synthetic_density)
    orig_mask = activity_mask(original_density)
    syn_mask = activity_mask(synthetic_density)
    intersection = np.logical_and(orig_mask, syn_mask).sum()
    union = np.logical_or(orig_mask, syn_mask).sum()

    original_duration_s = float((original[-1, 0] - original[0, 0]) / 1e6)
    synthetic_duration_s = float((synthetic[-1, 0] - synthetic[0, 0]) / 1e6)

    return {
        "original_event_count": int(len(original)),
        "synthetic_event_count": int(len(synthetic)),
        "event_count_ratio": float(len(synthetic) / len(original)) if len(original) else np.nan,
        "original_duration_s": original_duration_s,
        "synthetic_duration_s": synthetic_duration_s,
        "original_rate_eps": float(len(original) / original_duration_s) if original_duration_s else np.nan,
        "synthetic_rate_eps": float(len(synthetic) / synthetic_duration_s) if synthetic_duration_s else np.nan,
        "original_positive_ratio": float(original[:, 3].mean()) if len(original) else np.nan,
        "synthetic_positive_ratio": float(synthetic[:, 3].mean()) if len(synthetic) else np.nan,
        "density_mae": float(np.mean(np.abs(original_n - synthetic_n))),
        "density_mse": float(np.mean((original_n - synthetic_n) ** 2)),
        "activity_mask_iou": float(intersection / union) if union else np.nan,
    }


def export_sample(spec: SampleSpec) -> dict[str, float]:
    paths = sample_paths(spec)
    output_dir = paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    original = load_original_events(paths["original_h5"])
    synthetic = load_synthetic_events(paths["synthetic_h5"])

    original_preview = render_event_preview(original)
    synthetic_preview = render_event_preview(synthetic)
    save_image(output_dir / "original_preview.png", original_preview)
    save_image(output_dir / "synthetic_preview.png", synthetic_preview)
    save_preview_figure(output_dir / "preview_side_by_side.png", original_preview, synthetic_preview)

    save_image(output_dir / "original_accumulated_frame.png", render_accumulated_frame(original))
    save_image(output_dir / "synthetic_accumulated_frame.png", render_accumulated_frame(synthetic))

    start_us = int(max(original[0, 0], synthetic[0, 0]))
    duration_us = shared_duration_us(original, synthetic)
    original_strip = make_window_strip(original, start_us, duration_us)
    synthetic_strip = make_window_strip(synthetic, start_us, duration_us)
    save_window_strip_figure(output_dir / "temporal_window_strip.png", original_strip, synthetic_strip)

    save_density_figure(
        output_dir / "density_comparison.png",
        event_density_map(original),
        event_density_map(synthetic),
    )
    save_rate_figure(output_dir / "event_rate_comparison.png", original, synthetic)
    save_side_by_side_video(
        output_dir / "side_by_side_event_video.mp4",
        original,
        synthetic,
        spec.condition,
    )

    metrics = compute_metrics(original, synthetic)
    metrics["condition"] = spec.condition
    metrics["sample_id"] = spec.sample_id
    metrics["shared_duration_s"] = duration_us / 1e6

    with (output_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def export_selected_samples() -> pd.DataFrame:
    rows = [export_sample(spec) for spec in SELECTED_SAMPLES]
    df = pd.DataFrame(rows).sort_values("condition").reset_index(drop=True)
    DV_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(DV_OUTPUT_ROOT / "overview_metrics.csv", index=False)
    return df


def build_overview_dataframe() -> pd.DataFrame:
    rows = []
    for spec in SELECTED_SAMPLES:
        paths = sample_paths(spec)
        original = load_original_events(paths["original_h5"])
        synthetic = load_synthetic_events(paths["synthetic_h5"])
        rows.append(
            {
                "condition": spec.condition,
                "sample_id": spec.sample_id,
                "original_events": len(original),
                "synthetic_events": len(synthetic),
                "event_ratio": len(synthetic) / len(original),
                "original_duration_s": (original[-1, 0] - original[0, 0]) / 1e6,
                "synthetic_duration_s": (synthetic[-1, 0] - synthetic[0, 0]) / 1e6,
            }
        )
    return pd.DataFrame(rows).sort_values("condition").reset_index(drop=True)


if __name__ == "__main__":
    df = export_selected_samples()
    print(df.to_string(index=False))
