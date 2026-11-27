#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import dv_processing as dv
import h5py
import numpy as np


VIDEO_FPS = 24
VIDEO_SCALE = 2
VIDEO_HEADER = 56
VIDEO_FOOTER = 34


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render a single event-stream H5 file to a human-viewable MP4 using dv-processing."
    )
    parser.add_argument("--input-h5", type=Path, required=True, help="Path to synthetic_events.h5")
    parser.add_argument("--output-mp4", type=Path, required=True, help="Target MP4 path")
    parser.add_argument("--label", default="Event stream", help="Header label for the video")
    parser.add_argument("--fps", type=int, default=VIDEO_FPS, help="Visualization FPS")
    return parser.parse_args()


def load_synthetic_events(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        events = h5["events"][:]
    return events.astype(np.int64, copy=False)


def infer_resolution(input_h5: Path, events: np.ndarray) -> tuple[int, int]:
    metadata_path = input_h5.with_name("metadata.json")
    if metadata_path.exists():
        import json

        with metadata_path.open("r") as f:
            metadata = json.load(f)
        width = metadata.get("output_width")
        height = metadata.get("output_height")
        if width and height:
            return int(width), int(height)

    width = int(events[:, 1].max()) + 1
    height = int(events[:, 2].max()) + 1
    return width, height


def events_to_store(events: np.ndarray) -> dv.EventStore:
    store = dv.EventStore()
    for t_us, x, y, p in events:
        store.push_back(int(t_us), int(x), int(y), bool(p))
    return store


def slice_events(events: np.ndarray, start_us: int, end_us: int) -> np.ndarray:
    mask = (events[:, 0] >= start_us) & (events[:, 0] < end_us)
    return events[mask]


def blank_event_image(resolution: tuple[int, int]) -> np.ndarray:
    return np.full((resolution[1], resolution[0], 3), 255, dtype=np.uint8)


def render_event_preview_or_blank(events: np.ndarray, resolution: tuple[int, int]) -> np.ndarray:
    if len(events) == 0:
        return blank_event_image(resolution)
    visualizer = dv.visualization.EventVisualizer(resolution)
    return visualizer.generateImage(events_to_store(events))


def upscale_event_image(image: np.ndarray, scale: int = VIDEO_SCALE) -> np.ndarray:
    return cv2.resize(
        image,
        (image.shape[1] * scale, image.shape[0] * scale),
        interpolation=cv2.INTER_NEAREST,
    )


def compose_single_frame(image_bgr: np.ndarray, title: str, footer: str) -> np.ndarray:
    image_bgr = upscale_event_image(image_bgr)
    height = image_bgr.shape[0]
    width = image_bgr.shape[1]
    canvas = np.full((height + VIDEO_HEADER + VIDEO_FOOTER, width, 3), 255, dtype=np.uint8)
    canvas[VIDEO_HEADER:VIDEO_HEADER + height, :] = image_bgr
    cv2.putText(canvas, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(canvas, footer, (12, height + VIDEO_HEADER + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2, cv2.LINE_AA)
    return canvas


def save_event_video(path: Path, events: np.ndarray, resolution: tuple[int, int], label: str, fps: int) -> None:
    start_us = int(events[0, 0])
    duration_us = int(events[-1, 0] - events[0, 0])
    frame_step_us = max(1, int(round(1_000_000 / fps)))
    frame_count = max(1, int(np.ceil(duration_us / frame_step_us)))

    scaled_height = resolution[1] * VIDEO_SCALE
    scaled_width = resolution[0] * VIDEO_SCALE
    frame_height = scaled_height + VIDEO_HEADER + VIDEO_FOOTER
    frame_width = scaled_width

    path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = path.with_name(path.stem + "_raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")

    try:
        for index in range(frame_count):
            frame_start = start_us + index * frame_step_us
            frame_end = min(start_us + duration_us, frame_start + frame_step_us)
            event_slice = slice_events(events, frame_start, frame_end)
            image = render_event_preview_or_blank(event_slice, resolution)
            footer = (
                f"t={((frame_start - start_us) / 1e6):.2f}s"
                f" | events={len(event_slice)}"
            )
            frame = compose_single_frame(image, label, footer)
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
    events = load_synthetic_events(args.input_h5)
    if len(events) == 0:
        raise RuntimeError(f"No events found in {args.input_h5}")
    resolution = infer_resolution(args.input_h5, events)
    save_event_video(args.output_mp4, events, resolution, args.label, args.fps)
    print(f"Wrote {args.output_mp4}")


if __name__ == "__main__":
    main()
