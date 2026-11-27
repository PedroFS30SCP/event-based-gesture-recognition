#!/usr/bin/env python3
"""Generate external EHWGesture recording lists from the benchmark subject split."""

import argparse
import re
from pathlib import Path

import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "ehwgesture_subject_split.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ehw-root", type=Path, required=True,
                        help="External EHWGesture root containing DataEvent.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="External directory for trials_to_train/val/test.txt.")
    parser.add_argument("--split-config", type=Path, default=DEFAULT_CONFIG,
                        help="Subject assignment YAML; defaults to the packaged protocol.")
    return parser.parse_args()


def canonical_sample_id(path, data_root):
    relative = path.relative_to(data_root)
    if len(relative.parts) < 4:
        raise ValueError("Unexpected DataEvent path layout: {}".format(path))
    subject = relative.parts[0]
    match = re.match(r"X0*([0-9]+)$", subject)
    if match:
        subject = "X{:02d}".format(int(match.group(1)))
    hand = relative.parts[1].split("_")[-1]
    code = path.stem
    for prefix in ("dvSave-", "dvSave_"):
        if code.startswith(prefix):
            code = code[len(prefix):]
            break
    return "{}_{}_{}".format(subject, hand, code)


def main():
    args = parse_args()
    data_root = args.ehw_root / "DataEvent"
    if not data_root.is_dir():
        raise FileNotFoundError("DataEvent directory not found: {}".format(data_root))

    with args.split_config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    subjects = {
        split: set(config["splits"][split])
        for split in ("train", "validation", "test")
    }
    subject_to_split = {}
    for split, identifiers in subjects.items():
        output_split = "val" if split == "validation" else split
        for subject in identifiers:
            if subject in subject_to_split:
                raise ValueError("Subject assigned to more than one split: {}".format(subject))
            subject_to_split[subject] = output_split

    recordings = {"train": [], "val": [], "test": []}
    seen = set()
    for path in sorted(data_root.rglob("*.aedat4")):
        sample_id = canonical_sample_id(path, data_root)
        subject = sample_id.split("_", 1)[0]
        if subject not in subject_to_split:
            raise ValueError("No configured split for subject {} ({})".format(subject, path))
        if sample_id in seen:
            raise ValueError("Duplicate canonical recording ID: {}".format(sample_id))
        seen.add(sample_id)
        recordings[subject_to_split[subject]].append(sample_id)

    if not seen:
        raise RuntimeError("No .aedat4 recordings found below {}".format(data_root))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, sample_ids in recordings.items():
        target = args.output_dir / "trials_to_{}.txt".format(split)
        target.write_text("".join(sample_id + "\n" for sample_id in sample_ids), encoding="utf-8")
        print("{}: {} recordings -> {}".format(split, len(sample_ids), target))
    print("Total recordings: {}".format(len(seen)))


if __name__ == "__main__":
    main()
