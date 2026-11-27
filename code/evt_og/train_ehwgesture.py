import argparse
import copy
import json
import os

from trainer_ehwgesture import get_best_weights, train


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune EvT-OG on the full EHWGesture dataset with early stopping."
    )
    parser.add_argument(
        "--pretrained-model-dir",
        default=os.environ.get("EVTOG_DVS128_RUN", "/tmp/benchmark_runs/evt_og/dvs128_11cls"),
        help="Directory containing the pretrained DVS128-11 model and weights.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size. Reduce if you hit memory issues.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of dataloader workers.",
    )
    parser.add_argument(
        "--val-workers",
        type=int,
        default=0,
        help="Validation dataloader workers. Default 0 avoids sparse worker segfaults seen on EHWGesture.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=80,
        help="Maximum fine-tuning epochs before early stopping.",
    )
    parser.add_argument(
        "--gpus",
        default="0",
        help="Lightning GPU setting. Use 0 for CPU-only runs.",
    )
    parser.add_argument(
        "--output-name",
        default="ehwgesture_finetune_earlystop",
        help="Run-name folder created under --results.",
    )
    parser.add_argument(
        "--results",
        default=os.environ.get("BENCHMARK_RUNS_ROOT", "/tmp/benchmark_runs") + "/evt_og",
        help="External root directory for training checkpoints and logs.",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Optional checkpoint path to resume an interrupted EHWGesture run.",
    )
    parser.add_argument(
        "--data-folder",
        default=os.environ.get("EHW_EVT_FRAMES_ROOT", "/tmp/benchmark_data/evt_og/EHWGesture/clean_dataset_frames_12000_320x240"),
        help="External preprocessed EHWGesture event-frame folder.",
    )
    parser.add_argument(
        "--event-width",
        type=int,
        default=320,
        help="Width of the preprocessed EHWGesture event frames.",
    )
    parser.add_argument(
        "--event-height",
        type=int,
        default=240,
        help="Height of the preprocessed EHWGesture event frames.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=None,
        help="Override EvT patch size for alternate EHW resolutions.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    path_results = args.results
    pretrained_dir = args.pretrained_model_dir
    all_params_path = os.path.join(pretrained_dir, "all_params.json")
    pretrained_ckpt_path = None
    if args.resume_from is None:
        pretrained_ckpt_path = get_best_weights(pretrained_dir, metric="val_acc", mode="max")

    base_params = json.load(open(all_params_path, "r"))
    train_params = copy.deepcopy(base_params)

    train_params["data_params"]["dataset_name"] = "EHWGesture"
    train_params["data_params"]["batch_size"] = args.batch_size
    train_params["data_params"]["sample_repetitions"] = 1
    train_params["data_params"]["workers"] = args.workers
    train_params["data_params"]["val_workers"] = args.val_workers
    train_params["data_params"]["pin_memory"] = True
    train_params["data_params"]["balance"] = False
    train_params["data_params"]["classes_to_exclude"] = []
    if args.data_folder is not None:
        train_params["data_params"]["data_folder"] = args.data_folder
    if args.event_width is not None:
        train_params["data_params"]["width"] = args.event_width
    if args.event_height is not None:
        train_params["data_params"]["height"] = args.event_height
    if args.patch_size is not None:
        train_params["data_params"]["patch_size"] = args.patch_size
    train_params["data_params"]["augmentation_params"] = {
        "max_sample_len_ms": 504,
        "random_frame_size": 0.75,
        "random_shift": True,
        "drop_token": [0.1, "random"],
        "h_flip": False,
    }

    train_params["training_params"]["gpus"] = args.gpus
    train_params["training_params"]["max_epochs"] = args.max_epochs
    train_params["training_params"]["log_every_n_steps"] = 50
    train_params["training_params"]["stochastic_weight_avg"] = False

    if train_params["optim_params"]["scheduler"]["name"] == "one_cycle_lr":
        train_params["optim_params"]["scheduler"]["params"]["epochs"] = args.max_epochs
        train_params["optim_params"]["scheduler"]["params"]["steps_per_epoch"] = 1

    train_params["clf_params"]["opt_classes"] = 5
    train_params["logger_params"]["csv"]["save_dir"] = "{}"

    for k, v in train_params["callbacks_params"]:
        if k == "early_stopping":
            v["monitor"] = "val_loss_total"
            v["mode"] = "min"
            v["patience"] = 10
            v["min_delta"] = 0.0001
        if k == "model_chck":
            v["dirpath"] = "{}/weights/"
            v["filename"] = "{epoch}-{val_loss_total:.5f}-{val_loss_clf:.5f}-{val_acc:.5f}"
            v["save_top_k"] = 1

    path_model = train(
        args.output_name,
        path_results,
        data_params=train_params["data_params"],
        backbone_params=train_params["backbone_params"],
        clf_params=train_params["clf_params"],
        training_params=train_params["training_params"],
        optim_params=train_params["optim_params"],
        callback_params=train_params["callbacks_params"],
        logger_params=train_params["logger_params"],
        pretrained_ckpt_path=pretrained_ckpt_path,
        resume_ckpt_path=args.resume_from,
    )
    print("Fine-tuning path:", path_model)


if __name__ == "__main__":
    main()
