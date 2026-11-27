#!/usr/bin/env python3
"""Train the EvT-OG DVS128 classifier from the packaged architecture recipe."""

import argparse
import copy
import json
import os
from pathlib import Path

from trainer import train


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS = PACKAGE_ROOT / "configs" / "evt_og" / "DVS128_11_24ms_dwn" / "all_params.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-params", type=Path, default=DEFAULT_PARAMS)
    parser.add_argument(
        "--data-folder",
        default=os.environ.get("EVTOG_DVS128_FRAMES_ROOT", "/tmp/benchmark_data/evt_og/DVS128/clean_dataset_frames_12000"),
        help="External DVS128 EvT-OG event-frame root containing train/val/test folders.",
    )
    parser.add_argument(
        "--results",
        default=os.environ.get("BENCHMARK_RUNS_ROOT", "/tmp/benchmark_runs") + "/evt_og",
        help="External directory for checkpoints and run metadata.",
    )
    parser.add_argument("--run-name", default="dvs128_11cls")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--gpus", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    with args.reference_params.open("r", encoding="utf-8") as handle:
        params = copy.deepcopy(json.load(handle))
    params["data_params"]["data_folder"] = args.data_folder
    if args.batch_size is not None:
        params["data_params"]["batch_size"] = args.batch_size
    if args.workers is not None:
        params["data_params"]["workers"] = args.workers
    if args.gpus is not None:
        params["training_params"]["gpus"] = args.gpus
    params["logger_params"]["csv"]["save_dir"] = "{}"
    for name, callback in params["callbacks_params"]:
        if name == "model_chck":
            callback["dirpath"] = "{}/weights/"
    run_dir = train(args.run_name, args.results, **params)
    print("Training run:", run_dir)


if __name__ == "__main__":
    main()
