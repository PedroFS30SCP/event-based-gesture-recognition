import argparse
import csv
import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ehwgesture_split_dataset_6s import (
    SENSOR_HEIGHT,
    SENSOR_WIDTH,
    TEST_SUBJECTS,
    TRAIN_SUBJECTS,
    VAL_SUBJECTS,
    _canonical_code,
    _canonical_subject,
    _eventstore_to_numpy,
)


DEFAULT_SHARE_TOKEN = None  # supply the dataset access token at runtime
DEFAULT_WEBDAV_ROOT = "https://drive.cloud.polito.it/public.php/webdav/DataEvent"
HANDS = ("LEFT", "RIGHT")
TRIALS = (1, 2)
NORMAL_CODES = {
    "FTN1",
    "FTN2",
    "OCN1",
    "OCN2",
    "PSN1",
    "PSN2",
    "NOSE1",
    "NOSE2",
    "TR1",
    "TR2",
}
MIN_SEGMENT_US = 5_000_000
MAX_SEGMENT_US = 8_000_000
NUM_SEGMENTS = 3


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Download normal-speed EHWGesture recordings from the public WebDAV share, "
            "split each recording into three variable-length raw .aedat4 clips with "
            "segment durations constrained to [5s, 8s], and store them in split-aware "
            "raw folders."
        )
    )
    parser.add_argument(
        "--webdav-root",
        default=DEFAULT_WEBDAV_ROOT,
        help="Public WebDAV root pointing to the remote DataEvent folder.",
    )
    parser.add_argument(
        "--share-token",
        required=True,
        help="Public share token used as the WebDAV username.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/tmp/benchmark_outputs/EHWGesture/5s_normal/320x240/raw"),
        help="Root folder where split-organized segmented raw .aedat4 clips will be written.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="train",
        help="Destination split folder under raw.",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Optional explicit subject override, e.g. --subjects X07 X09.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of remote source recordings to process.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing segmented .aedat4 outputs.",
    )
    return parser.parse_args()


def split_subjects(split: str):
    if split == "train":
        return sorted(TRAIN_SUBJECTS)
    if split == "val":
        return sorted(VAL_SUBJECTS)
    if split == "test":
        return sorted(TEST_SUBJECTS)
    raise ValueError(f"Unsupported split: {split}")


def generate_expected_relative_paths(subjects):
    rel_paths = []
    for subject in sorted(subjects):
        for hand in HANDS:
            hand_dir = f"{subject}_{hand}"
            for code in sorted(NORMAL_CODES):
                if code.startswith(("FT", "OC", "PS")):
                    gesture_dir = code[:2]
                elif code.startswith("NOSE"):
                    gesture_dir = "NOSE"
                elif code.startswith("TR"):
                    gesture_dir = "TR"
                else:
                    continue
                rel_paths.append(
                    Path(subject)
                    / hand_dir
                    / gesture_dir
                    / f"dvSave_{code}.aedat4"
                )
    return rel_paths


def remote_url_for(rel_path, webdav_root):
    return f"{webdav_root.rstrip('/')}/{rel_path.as_posix()}"


def download_file(url, destination, share_token):
    cmd = [
        "curl",
        "-fL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "-u",
        f"{share_token}:",
        url,
        "-o",
        str(destination),
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        output = (result.stdout or "").strip().splitlines()
        tail = output[-1] if output else "no curl output"
        raise RuntimeError(f"download failed with exit {result.returncode}: {tail}")


def _canonical_sample_id(path: Path):
    subject = _canonical_subject(path.parts[-4])
    hand = path.parts[-3].split("_")[-1]
    code = _canonical_code(path.stem)
    return f"{subject}_{hand}_{code}"


def _read_all_events_aedat4(path: Path):
    try:
        import dv_processing as dv
    except Exception as exc:
        raise RuntimeError("dv-processing is required to read EHWGesture .aedat4 files.") from exc

    tmp_dir = None
    read_path = str(path)
    if not str(path).endswith(".aedat4"):
        tmp_dir = tempfile.mkdtemp(prefix="ehw_5s_aedat4_")
        tmp_path = Path(tmp_dir) / f"{path.name}.aedat4"
        shutil.copy2(path, tmp_path)
        read_path = str(tmp_path)

    events_list = []

    if hasattr(dv.io, "AedatFile"):
        reader = dv.io.AedatFile(read_path)
        for method_name in ("getEvents", "readEvents"):
            if hasattr(reader, method_name):
                ev = getattr(reader, method_name)()
                if ev is not None:
                    events_list.append(ev)
                break

        if not events_list and hasattr(reader, "__getitem__"):
            try:
                stream = reader["events"]
                for stream_method in ("read", "readEvents", "getNextEventBatch"):
                    if hasattr(stream, stream_method):
                        while True:
                            batch = getattr(stream, stream_method)()
                            if batch is None or (
                                hasattr(batch, "isEmpty") and batch.isEmpty()
                            ):
                                break
                            events_list.append(batch)
                        break
            except Exception:
                pass

        if not events_list and hasattr(reader, "__iter__"):
            for batch in reader:
                if batch is not None:
                    events_list.append(batch)

    if not events_list and hasattr(dv.io, "MonoCameraRecording"):
        reader = dv.io.MonoCameraRecording(read_path)
        if hasattr(reader, "isEventStreamAvailable") and not reader.isEventStreamAvailable():
            raise RuntimeError(f"No event stream available in {path}")
        if hasattr(reader, "getNextEventBatch"):
            while True:
                batch = reader.getNextEventBatch()
                if batch is None or (hasattr(batch, "isEmpty") and batch.isEmpty()):
                    break
                events_list.append(batch)

    arrays = []
    for ev in events_list:
        arr = _eventstore_to_numpy(ev)
        if arr is not None and len(arr) > 0:
            arrays.append(arr)

    if tmp_dir:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not arrays:
        raise RuntimeError(f"No events could be read from {path}")

    events = np.concatenate(arrays)
    if events.dtype.names is not None:
        names = set(events.dtype.names)
        t_key = "t" if "t" in names else "timestamp"
        p_key = "p" if "p" in names else "polarity"
        x = events["x"].astype(np.int32)
        y = events["y"].astype(np.int32)
        t = events[t_key].astype(np.int64)
        p = np.asarray(events[p_key]).astype(np.int32)
    else:
        t = events[:, 0].astype(np.int64)
        x = events[:, 1].astype(np.int32)
        y = events[:, 2].astype(np.int32)
        p = events[:, 3].astype(np.int32)

    p = np.where(p > 0, 1, 0).astype(np.int32)
    packed = np.stack([x, y, t, p], axis=1)
    if packed.shape[0] > 1 and np.any(packed[1:, 2] < packed[:-1, 2]):
        order = np.argsort(packed[:, 2], kind="stable")
        packed = packed[order]
    return packed


def deterministic_segment_durations(total_us: int, sample_id: str):
    min_total = NUM_SEGMENTS * MIN_SEGMENT_US
    max_total = NUM_SEGMENTS * MAX_SEGMENT_US
    if total_us < min_total or total_us > max_total:
        raise RuntimeError(
            f"Recording duration {total_us}us is outside feasible range "
            f"[{min_total}, {max_total}] for {NUM_SEGMENTS} segments in [5s, 8s]."
        )

    slack = total_us - min_total
    if slack == 0:
        return [MIN_SEGMENT_US] * NUM_SEGMENTS

    seed = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)

    # Partition the available slack across three segments, while ensuring
    # no segment exceeds +3s relative to the 5s floor.
    for _ in range(2048):
        if slack <= 0:
            extras = np.array([0, 0, 0], dtype=np.int64)
        else:
            cuts = np.sort(rng.uniform(0.0, float(slack), size=NUM_SEGMENTS - 1))
            cuts = np.concatenate(([0.0], cuts, [float(slack)]))
            extras = np.diff(cuts)
            extras = np.rint(extras).astype(np.int64)
            delta = int(slack - int(extras.sum()))
            extras[-1] += delta

        if np.all(extras >= 0) and np.all(extras <= (MAX_SEGMENT_US - MIN_SEGMENT_US)):
            durations = (extras + MIN_SEGMENT_US).tolist()
            if sum(durations) == total_us and all(MIN_SEGMENT_US <= d <= MAX_SEGMENT_US for d in durations):
                return durations

    raise RuntimeError(
        f"Could not derive valid 3-way [5s,8s] partition for {sample_id} with duration {total_us}us"
    )


def split_events_into_segments(events: np.ndarray, sample_id: str):
    start_t = int(events[0, 2])
    total_us = int(events[-1, 2] - start_t)
    durations = deterministic_segment_durations(total_us, sample_id)

    segments = []
    cursor = start_t
    for segment_index, duration_us in enumerate(durations, start=1):
        seg_start = cursor
        seg_end = seg_start + duration_us
        if segment_index == len(durations):
            mask = (events[:, 2] >= seg_start) & (events[:, 2] <= events[-1, 2])
        else:
            mask = (events[:, 2] >= seg_start) & (events[:, 2] < seg_end)
        segment_array = events[mask].copy()
        if segment_array.shape[0] == 0:
            raise RuntimeError(f"Segment {segment_index} is empty for {sample_id}")
        segment_array[:, 2] -= seg_start
        segments.append((segment_index, duration_us, segment_array))
        cursor = seg_end
    return segments


def _write_aedat4_events(path: Path, events: np.ndarray):
    import dv_processing as dv

    if events.shape[0] > 1:
        order = np.argsort(events[:, 2], kind="stable")
        events = events[order]

    config = dv.io.MonoCameraWriter.EventOnlyConfig("EHWGesture_5s", (SENSOR_WIDTH, SENSOR_HEIGHT))
    writer = dv.io.MonoCameraWriter(str(path), config)
    store = dv.EventStore()
    for x, y, t, p in events:
        store.push_back(int(t), int(x), int(y), bool(p))
    writer.writeEvents(store)


def process_one_recording(source_path: Path, sample_id: str, raw_split_root: Path, overwrite: bool):
    subject, hand, code = sample_id.split("_", 2)
    if code.startswith(("FT", "OC", "PS")):
        gesture_dir = code[:2]
    elif code.startswith("NOSE"):
        gesture_dir = "NOSE"
    elif code.startswith("TR"):
        gesture_dir = "TR"
    else:
        raise ValueError(f"Unsupported EHWGesture code: {code}")

    clips_dir = raw_split_root / subject / f"{subject}_{hand}" / gesture_dir
    clips_dir.mkdir(parents=True, exist_ok=True)

    events = _read_all_events_aedat4(source_path)
    segments = split_events_into_segments(events, sample_id)

    manifest_rows = []
    for segment_index, duration_us, segment_array in segments:
        segment_id = f"{sample_id}_seg{segment_index:02d}"
        clip_path = clips_dir / f"{segment_id}.aedat4"
        if overwrite or not clip_path.exists():
            _write_aedat4_events(clip_path, segment_array)
        manifest_rows.append(
            {
                "source_sample_id": sample_id,
                "segment_id": segment_id,
                "segment_index": segment_index,
                "source_path": str(source_path),
                "clip_aedat4": str(clip_path),
                "num_events": int(segment_array.shape[0]),
                "duration_us": int(duration_us),
            }
        )
    return manifest_rows


def main():
    args = parse_args()
    subjects = sorted(set(args.subjects)) if args.subjects is not None else split_subjects(args.split)
    expected_paths = generate_expected_relative_paths(subjects)
    if args.limit is not None:
        expected_paths = expected_paths[: args.limit]

    raw_split_root = args.output_root / args.split
    raw_split_root.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    failed = []

    print(f"Subjects: {', '.join(subjects)}", flush=True)
    print(f"Remote WebDAV root: {args.webdav_root}", flush=True)
    print(f"Raw output root: {raw_split_root}", flush=True)
    print(f"Expected remote files: {len(expected_paths)}", flush=True)

    with tempfile.TemporaryDirectory(prefix="ehw_5s_remote_") as tmp_dir:
        tmp_dir = Path(tmp_dir)
        total = len(expected_paths)
        for idx, rel_path in enumerate(expected_paths, start=1):
            structured_tmp_path = tmp_dir / rel_path
            sample_id = _canonical_sample_id(structured_tmp_path)
            print(f"[{idx}/{total}] {sample_id}", flush=True)

            source_path = structured_tmp_path
            source_path.parent.mkdir(parents=True, exist_ok=True)
            url = remote_url_for(rel_path, args.webdav_root)
            try:
                download_file(url, source_path, args.share_token)
                manifest_rows.extend(
                    process_one_recording(
                        source_path=source_path,
                        sample_id=sample_id,
                        raw_split_root=raw_split_root,
                        overwrite=args.overwrite,
                    )
                )
            except Exception as exc:
                failed.append((sample_id, str(exc)))
                print(f"[warn] failed {sample_id}: {exc}", flush=True)
            finally:
                if source_path.exists():
                    source_path.unlink()

    manifest_path = args.output_root / f"segments_manifest_{args.split}.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source_sample_id",
                "segment_id",
                "segment_index",
                "source_path",
                "clip_aedat4",
                "num_events",
                "duration_us",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Wrote manifest: {manifest_path}", flush=True)
    if failed:
        print(f"[warn] Failed recordings: {len(failed)}", flush=True)
        for sample_id, err in failed[:20]:
            print(f"  {sample_id} | {err}", flush=True)
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more", flush=True)
    else:
        print("Done: remote 5s_normal raw build finished successfully.", flush=True)


if __name__ == "__main__":
    main()
