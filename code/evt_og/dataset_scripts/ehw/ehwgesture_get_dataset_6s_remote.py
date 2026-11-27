import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from ehwgesture_split_dataset_6s import (
    ALLOWED_CODES,
    TRAIN_SUBJECTS,
    TEST_SUBJECTS,
    VAL_SUBJECTS,
    _canonical_sample_id,
    _scan_dataevent_paths,
    process_one_recording,
)


DEFAULT_SHARE_TOKEN = None  # supply the dataset access token at runtime
DEFAULT_WEBDAV_ROOT = "https://drive.cloud.polito.it/public.php/webdav/DataEvent"
HANDS = ("LEFT", "RIGHT")
TRIALS = (1, 2)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Download EHWGesture .aedat4 files from the public Polito WebDAV share, "
            "slice them into fixed 6-second windows, and build split-specific "
            "clean_dataset samples for EvT-OG."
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
        "--local-dataevent-root",
        type=Path,
        default=Path("/tmp/benchmark_data/EHWGesture/DataEvent"),
        help=(
            "Optional local DataEvent root. Used only when --include-local-existing "
            "is set, so already present .aedat4 files can be reused."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/tmp/benchmark_outputs/EHWGesture/320x240_6s"),
        help="Output dataset root containing raw_at_6s and clean_dataset/<split>.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="train",
        help="Destination split folder under clean_dataset.",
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
        help="Overwrite existing .aedat4 clips and clean_dataset .pckl outputs.",
    )
    parser.add_argument(
        "--include-local-existing",
        action="store_true",
        help=(
            "Also process remote targets that already exist locally under "
            "--local-dataevent-root."
        ),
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
            for code in sorted(ALLOWED_CODES):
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


def main():
    args = parse_args()
    subjects = sorted(set(args.subjects)) if args.subjects is not None else split_subjects(args.split)
    expected_paths = generate_expected_relative_paths(subjects)
    if args.limit is not None:
        expected_paths = expected_paths[: args.limit]

    local_sample_paths = {}
    if args.include_local_existing and args.local_dataevent_root.exists():
        local_sample_paths = _scan_dataevent_paths(args.local_dataevent_root)

    aedat_output_root = args.output_root / "raw_at_6s"
    pckl_output_root = args.output_root / "clean_dataset" / args.split
    aedat_output_root.mkdir(parents=True, exist_ok=True)
    pckl_output_root.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    source_summary_rows = []
    failed = []

    print(f"Subjects: {', '.join(subjects)}", flush=True)
    print(f"Remote WebDAV root: {args.webdav_root}", flush=True)
    print(f"AEDAT output root: {aedat_output_root}", flush=True)
    print(f"PCKL output root: {pckl_output_root}", flush=True)
    print(f"Expected remote files: {len(expected_paths)}", flush=True)

    with tempfile.TemporaryDirectory(prefix="ehw_6s_remote_") as tmp_dir:
        tmp_dir = Path(tmp_dir)
        total = len(expected_paths)
        for idx, rel_path in enumerate(expected_paths, start=1):
            structured_tmp_path = tmp_dir / rel_path
            sample_id = _canonical_sample_id(structured_tmp_path)
            print(f"[{idx}/{total}] {sample_id}", flush=True)

            local_path = local_sample_paths.get(sample_id)
            if local_path is not None:
                source_path = local_path
            else:
                source_path = structured_tmp_path
                source_path.parent.mkdir(parents=True, exist_ok=True)
                url = remote_url_for(rel_path, args.webdav_root)
                try:
                    download_file(url, source_path, args.share_token)
                except Exception as exc:
                    failed.append((sample_id, str(exc)))
                    source_summary_rows.append(
                        {
                            "source_sample_id": sample_id,
                            "source_path": str(source_path),
                            "label": "",
                            "status": "failed",
                            "segments_written": 0,
                            "error": str(exc),
                        }
                    )
                    print(f"[warn] failed download {sample_id}: {exc}", flush=True)
                    continue

            try:
                recording_manifest_rows, source_summary_row = process_one_recording(
                    source_path=source_path,
                    sample_id=sample_id,
                    aedat_output_root=aedat_output_root,
                    pckl_output_root=pckl_output_root,
                    overwrite=args.overwrite,
                )
                manifest_rows.extend(recording_manifest_rows)
                source_summary_rows.append(source_summary_row)
            except Exception as exc:
                failed.append((sample_id, str(exc)))
                source_summary_rows.append(
                    {
                        "source_sample_id": sample_id,
                        "source_path": str(source_path),
                        "label": "",
                        "status": "failed",
                        "segments_written": 0,
                        "error": str(exc),
                    }
                )
                print(f"[warn] failed preprocess {sample_id}: {exc}", flush=True)
            finally:
                if tmp_dir in source_path.parents and source_path.exists():
                    source_path.unlink()

    import csv

    manifest_path = args.output_root / f"segments_manifest_{args.split}.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source_sample_id",
                "segment_id",
                "segment_index",
                "label",
                "source_path",
                "clip_aedat4",
                "clip_pckl",
                "num_events",
                "duration_us",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    source_manifest_path = args.output_root / f"source_recordings_manifest_{args.split}.csv"
    with source_manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source_sample_id",
                "source_path",
                "label",
                "status",
                "segments_written",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(source_summary_rows)

    print(f"Wrote manifest: {manifest_path}", flush=True)
    print(f"Wrote source summary: {source_manifest_path}", flush=True)

    if failed:
        print(f"[warn] Failed recordings: {len(failed)}", flush=True)
        for sample_id, err in failed[:20]:
            print(f"  {sample_id} | {err}", flush=True)
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more", flush=True)
    else:
        print("Done: remote 6-second clean_dataset build finished successfully.", flush=True)


if __name__ == "__main__":
    main()
