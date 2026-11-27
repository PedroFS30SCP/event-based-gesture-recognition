#!/usr/bin/env python3
"""Train the EvT+ DVS128 classifier with external data and output roots."""

import argparse
import copy
import json
import os
import random
from pathlib import Path
import sys

import numpy as np
import torch

EVT_PLUS_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
if str(EVT_PLUS_ROOT) not in sys.path:
    sys.path.insert(0, str(EVT_PLUS_ROOT))

from trainer import train

DEFAULT_PARAMS = PACKAGE_ROOT / "configs" / "evt_plus" / "DVS128_11CLS" / "all_params.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-frames", required=True,
                        help="External EvT+ DVS128 frame root with train/test subfolders.")
    parser.add_argument("--reference-params", type=Path, default=DEFAULT_PARAMS)
    parser.add_argument("--results", required=True,
                        help="External directory for checkpoints, metadata, and logs.")
    parser.add_argument("--folder-name", default="dvs128_11cls")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--gpus", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    with args.reference_params.open("r", encoding="utf-8") as handle:
        params = copy.deepcopy(json.load(handle))
    params["data_params"]["path_dataset"] = args.dataset_frames
    params["data_params"]["val_split"] = "val"
    if args.batch_size is not None:
        params["data_params"]["batch_size"] = args.batch_size
    if args.workers is not None:
        params["data_params"]["num_workers"] = args.workers
    if args.gpus is not None:
        params["training_params"]["gpus"] = args.gpus
    params["logger_params"]["csv"]["save_dir"] = "{}"
    for name, callback in params["callbacks_params"]:
        if name == "model_chck":
            callback["dirpath"] = "{}/weights/"

    run_dir = train(
        args.folder_name,
        args.results,
        **params,
        seed=args.seed,
        deterministic=True,
    )
    print("Training run:", run_dir)


if __name__ == "__main__":
    main()
