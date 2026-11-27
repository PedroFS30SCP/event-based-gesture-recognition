#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import dv_processing as dv
import h5py
import numpy as np


RESOLUTION = (320, 240)
VIDEO_FPS = 24
VIDEO_SCALE = 2
VIDEO_GUTTER = 24
VIDEO_HEADER = 56
VIDEO_FOOTER = 34


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render three event-stream H5 files into a synchronized triptych MP4."
    )
    parser.add_argument("--input-a", type=Path, required=True, help="First H5 path")
    parser.add_argument("--label-a", required=True, help="First panel label")
    parser.add_argument("--input-b", type=Path, required=True, help="Second H5 path")
    parser.add_argument("--label-b", required=True, help="Second panel label")
    parser.add_argument("--input-c", type=Path, required=True, help="Third H5 path")
    parser.add_argument("--label-c", required=True, help="Third panel label")
    parser.add_argument("--output-mp4", type=Path, required=True, help="Target MP4 path")
    parser.add_argument("--fps", type=int, default=VIDEO_FPS, help="Visualization FPS")
    return parser.parse_args()


def load_original_events(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        events = np.column_stack([h5["t_us"][:], h5["x"][:], h5["y"][:], h5["p"][:]])
    return events.astype(np.int64, copy=False)


def load_synthetic_events(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        events = h5["events"][:]
    return events.astype(np.int64, copy=False)


def load_events_auto(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        if "events" in h5:
            return load_synthetic_events(path)
        return load_original_events(path)


def events_to_store(events: np.ndarray) -> dv.EventStore:
    store = dv.EventStore()
    for t_us, x, y, p in events:
        store.push_back(int(t_us), int(x), int(y), bool(p))
    return store


def slice_events(events: np.ndarray, start_us: int, end_us: int) -> np.ndarray:
    rel_ts = events[:, 0] - events[0, 0]
    mask = (rel_ts >= start_us) & (rel_ts < end_us)
    return events[mask]


def blank_event_image() -> np.ndarray:
    return np.full((RESOLUTION[1], RESOLUTION[0], 3), 255, dtype=np.uint8)


def render_event_preview_or_blank(events: np.ndarray) -> np.ndarray:
    if len(events) == 0:
        return blank_event_image()
    visualizer = dv.visualization.EventVisualizer(RESOLUTION)
    return visualizer.generateImage(events_to_store(events))


def upscale_event_image(image: np.ndarray, scale: int = VIDEO_SCALE) -> np.ndarray:
    return cv2.resize(
        image,
        (image.shape[1] * scale, image.shape[0] * scale),
        interpolation=cv2.INTER_NEAREST,
    )


def compose_triptych_frame(images_bgr: list[np.ndarray], titles: list[str], footer: str) -> np.ndarray:
    images_bgr = [upscale_event_image(image) for image in images_bgr]
    height = images_bgr[0].shape[0]
    width = images_bgr[0].shape[1]
    total_width = width * 3 + VIDEO_GUTTER * 2
    canvas = np.full((height + VIDEO_HEADER + VIDEO_FOOTER, total_width, 3), 255, dtype=np.uint8)

    for idx, image in enumerate(images_bgr):
        x0 = idx * (width + VIDEO_GUTTER)
        canvas[VIDEO_HEADER:VIDEO_HEADER + height, x0:x0 + width] = image
        cv2.putText(
            canvas,
            titles[idx],
            (x0 + 12, 30),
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


def shared_duration_us(streams: list[np.ndarray]) -> int:
    return min(int(events[-1, 0] - events[0, 0]) for events in streams)


def short_footer_label(label: str) -> str:
    return label.replace("Pipeline ", "P").replace(" synthetic", "-syn").replace(" original", "-orig")


def save_triptych_video(path: Path, streams: list[np.ndarray], labels: list[str], fps: int) -> None:
    duration_us = shared_duration_us(streams)
    frame_step_us = max(1, int(round(1_000_000 / fps)))
    frame_count = max(1, int(np.ceil(duration_us / frame_step_us)))

    scaled_height = RESOLUTION[1] * VIDEO_SCALE
    scaled_width = RESOLUTION[0] * VIDEO_SCALE
    frame_height = scaled_height + VIDEO_HEADER + VIDEO_FOOTER
    frame_width = scaled_width * 3 + VIDEO_GUTTER * 2

    path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = path.with_name(path.stem + "_raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")

    try:
        for index in range(frame_count):
            frame_start = index * frame_step_us
            frame_end = min(duration_us, frame_start + frame_step_us)
            slices = [slice_events(events, frame_start, frame_end) for events in streams]
            images = [render_event_preview_or_blank(events) for events in slices]
            footer_labels = [short_footer_label(label) for label in labels]
            footer = (
                f"t={(frame_start / 1e6):.2f}s"
                f" | {footer_labels[0]}={len(slices[0])} ev"
                f" | {footer_labels[1]}={len(slices[1])} ev"
                f" | {footer_labels[2]}={len(slices[2])} ev"
            )
            frame = compose_triptych_frame(images, labels, footer)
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
    completed = subprocess.run(ffmpeg_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed while encoding browser-compatible video for {path}")
    if raw_path.exists():
        raw_path.unlink()


def main():
    args = parse_args()
    streams = [
        load_events_auto(args.input_a),
        load_events_auto(args.input_b),
        load_events_auto(args.input_c),
    ]
    labels = [args.label_a, args.label_b, args.label_c]
    save_triptych_video(args.output_mp4, streams, labels, args.fps)
    print(f"Wrote {args.output_mp4}")


if __name__ == "__main__":
    main()
