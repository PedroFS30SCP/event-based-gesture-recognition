# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Multi-view test a video classification model."""

import numpy as np
import os
import pickle
import csv
import json
import torch
from fvcore.common.file_io import PathManager
import cv2
from einops import rearrange, reduce, repeat
import scipy.io

import timesformer.utils.checkpoint as cu
import timesformer.utils.distributed as du
import timesformer.utils.logging as logging
import timesformer.utils.misc as misc
try:
    import timesformer.visualization.tensorboard_vis as tb
except Exception:
    tb = None
from timesformer.datasets import loader
from timesformer.models import build_model
from timesformer.utils.meters import TestMeter

logger = logging.get_logger(__name__)


EHWGESTURE_CLASS_NAMES = ["FT", "OC", "PS", "NOSE", "TR"]


def _class_names(cfg, num_classes):
    if cfg.TEST.DATASET.lower() == "ehwgesture" and num_classes == len(
        EHWGESTURE_CLASS_NAMES
    ):
        return EHWGESTURE_CLASS_NAMES
    return [str(index) for index in range(num_classes)]


def _save_classification_metrics(test_meter, cfg):
    """Save final predictions, confusion matrices, recall, and sample counts."""
    if cfg.DATA.MULTI_LABEL:
        logger.warning("Skipping classification confusion metrics for multi-label data")
        return

    all_preds = test_meter.video_preds.detach().cpu()
    all_labels = test_meter.video_labels.detach().cpu().long()
    predicted_labels = torch.argmax(all_preds, dim=1)

    labels = all_labels.numpy()
    predictions = predicted_labels.numpy()
    num_classes = int(cfg.MODEL.NUM_CLASSES)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)

    support = confusion.sum(axis=1)
    correct = int(np.trace(confusion))
    total = int(confusion.sum())
    recall = np.divide(
        np.diag(confusion),
        support,
        out=np.zeros(num_classes, dtype=np.float64),
        where=support != 0,
    )
    normalized = np.divide(
        confusion,
        support[:, None],
        out=np.zeros_like(confusion, dtype=np.float64),
        where=support[:, None] != 0,
    )
    class_names = _class_names(cfg, num_classes)
    metrics_dir = os.path.join(cfg.OUTPUT_DIR, "evaluation_metrics")
    os.makedirs(metrics_dir, exist_ok=True)

    predictions_path = os.path.join(metrics_dir, "test_predictions.csv")
    with open(predictions_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_index", "true_class", "predicted_class", "correct"])
        for index, (true_label, predicted_label) in enumerate(zip(labels, predictions)):
            writer.writerow(
                [
                    index,
                    class_names[int(true_label)],
                    class_names[int(predicted_label)],
                    int(true_label == predicted_label),
                ]
            )

    counts_path = os.path.join(metrics_dir, "confusion_matrix_counts.csv")
    with open(counts_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred"] + class_names)
        for class_name, row in zip(class_names, confusion.tolist()):
            writer.writerow([class_name] + row)

    normalized_path = os.path.join(metrics_dir, "confusion_matrix_normalized.csv")
    with open(normalized_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred"] + class_names)
        for class_name, row in zip(class_names, normalized.tolist()):
            writer.writerow([class_name] + [f"{value:.8f}" for value in row])

    metrics = {
        "dataset": cfg.TEST.DATASET,
        "split": "test",
        "checkpoint": cfg.TEST.CHECKPOINT_FILE_PATH,
        "data_dir": cfg.DATA.PATH_TO_DATA_DIR,
        "path_prefix": cfg.DATA.PATH_PREFIX,
        "class_names": class_names,
        "num_samples": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy_percent": 100.0 * correct / total if total else 0.0,
        "top1_accuracy_percent": float(test_meter.stats.get("top1_acc", 0.0)),
        "top5_accuracy_percent": float(test_meter.stats.get("top5_acc", 0.0)),
        "per_class_support": support.tolist(),
        "per_class_recall_percent": (100.0 * recall).tolist(),
        "macro_recall_percent": float(100.0 * recall.mean()) if num_classes else 0.0,
        "confusion_matrix_counts": confusion.tolist(),
        "confusion_matrix_normalized": normalized.tolist(),
    }
    metrics_path = os.path.join(metrics_dir, "test_metrics.json")
    with open(metrics_path, "w") as handle:
        json.dump(metrics, handle, indent=2)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(8, 7), dpi=160)
        image = axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        axis.set_xticks(range(num_classes))
        axis.set_xticklabels(class_names, rotation=45, ha="right")
        axis.set_yticks(range(num_classes))
        axis.set_yticklabels(class_names)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(
            f"EHWGesture test confusion matrix\\n{correct}/{total} correct ({100.0 * correct / total:.2f}%)"
        )
        for row in range(num_classes):
            for column in range(num_classes):
                axis.text(
                    column,
                    row,
                    f"{normalized[row, column]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if normalized[row, column] > 0.5 else "black",
                    fontsize=8,
                )
        figure.tight_layout()
        figure.savefig(os.path.join(metrics_dir, "confusion_matrix.png"))
        plt.close(figure)
    except Exception as error:
        logger.warning("Could not save confusion-matrix PNG: %s", error)

    logger.info(
        "Saved test metrics: %d/%d correct (%.2f%%), macro recall %.2f%% to %s",
        correct,
        total,
        100.0 * correct / total if total else 0.0,
        100.0 * recall.mean() if num_classes else 0.0,
        metrics_dir,
    )


@torch.no_grad()
def perform_test(test_loader, model, test_meter, cfg, writer=None):
    """
    For classification:
    Perform mutli-view testing that uniformly samples N clips from a video along
    its temporal axis. For each clip, it takes 3 crops to cover the spatial
    dimension, followed by averaging the softmax scores across all Nx3 views to
    form a video-level prediction. All video predictions are compared to
    ground-truth labels and the final testing performance is logged.
    For detection:
    Perform fully-convolutional testing on the full frames without crop.
    Args:
        test_loader (loader): video testing loader.
        model (model): the pretrained video model to test.
        test_meter (TestMeter): testing meters to log and ensemble the testing
            results.
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
        writer (TensorboardWriter object, optional): TensorboardWriter object
            to writer Tensorboard log.
    """
    # Enable eval mode.
    model.eval()
    test_meter.iter_tic()

    for cur_iter, (inputs, labels, video_idx, meta) in enumerate(test_loader):
        if cfg.NUM_GPUS:
            # Transfer the data to the current GPU device.
            if isinstance(inputs, (list,)):
                for i in range(len(inputs)):
                    inputs[i] = inputs[i].cuda(non_blocking=True)
            else:
                inputs = inputs.cuda(non_blocking=True)

            # Transfer the data to the current GPU device.
            labels = labels.cuda()
            video_idx = video_idx.cuda()
            for key, val in meta.items():
                if isinstance(val, (list,)):
                    for i in range(len(val)):
                        val[i] = val[i].cuda(non_blocking=True)
                else:
                    meta[key] = val.cuda(non_blocking=True)
        test_meter.data_toc()

        if cfg.DETECTION.ENABLE:
            # Compute the predictions.
            preds = model(inputs, meta["boxes"])
            ori_boxes = meta["ori_boxes"]
            metadata = meta["metadata"]

            preds = preds.detach().cpu() if cfg.NUM_GPUS else preds.detach()
            ori_boxes = (
                ori_boxes.detach().cpu() if cfg.NUM_GPUS else ori_boxes.detach()
            )
            metadata = (
                metadata.detach().cpu() if cfg.NUM_GPUS else metadata.detach()
            )

            if cfg.NUM_GPUS > 1:
                preds = torch.cat(du.all_gather_unaligned(preds), dim=0)
                ori_boxes = torch.cat(du.all_gather_unaligned(ori_boxes), dim=0)
                metadata = torch.cat(du.all_gather_unaligned(metadata), dim=0)

            test_meter.iter_toc()
            # Update and log stats.
            test_meter.update_stats(preds, ori_boxes, metadata)
            test_meter.log_iter_stats(None, cur_iter)
        else:
            # Perform the forward pass.
            preds = model(inputs)

            # Gather all the predictions across all the devices to perform ensemble.
            if cfg.NUM_GPUS > 1:
                preds, labels, video_idx = du.all_gather(
                    [preds, labels, video_idx]
                )
            if cfg.NUM_GPUS:
                preds = preds.cpu()
                labels = labels.cpu()
                video_idx = video_idx.cpu()

            test_meter.iter_toc()
            # Update and log stats.
            test_meter.update_stats(
                preds.detach(), labels.detach(), video_idx.detach()
            )
            test_meter.log_iter_stats(cur_iter)

        test_meter.iter_tic()

    # Log epoch stats and print the final testing results.
    if not cfg.DETECTION.ENABLE:
        all_preds = test_meter.video_preds.clone().detach()
        all_labels = test_meter.video_labels
        if cfg.NUM_GPUS:
            all_preds = all_preds.cpu()
            all_labels = all_labels.cpu()
        if writer is not None:
            writer.plot_eval(preds=all_preds, labels=all_labels)

        if cfg.TEST.SAVE_RESULTS_PATH != "":
            save_path = os.path.join(cfg.OUTPUT_DIR, cfg.TEST.SAVE_RESULTS_PATH)

            with PathManager.open(save_path, "wb") as f:
                pickle.dump([all_preds, all_labels], f)

            logger.info(
                "Successfully saved prediction results to {}".format(save_path)
            )

    test_meter.finalize_metrics()
    _save_classification_metrics(test_meter, cfg)
    return test_meter


def test(cfg):
    """
    Perform multi-view testing on the pretrained video model.
    Args:
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
    """
    # Set up environment.
    du.init_distributed_training(cfg)
    # Set random seed from configs.
    np.random.seed(cfg.RNG_SEED)
    torch.manual_seed(cfg.RNG_SEED)

    # Setup logging format.
    logging.setup_logging(cfg.OUTPUT_DIR)

    # Print config.
    logger.info("Test with config:")
    logger.info(cfg)

    # Build the video model and print model statistics.
    model = build_model(cfg)
    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        misc.log_model_info(model, cfg, use_train_input=False)

    cu.load_test_checkpoint(cfg, model)

    # Create video testing loaders.
    test_loader = loader.construct_loader(cfg, "test")
    logger.info("Testing model for {} iterations".format(len(test_loader)))

    assert (
        len(test_loader.dataset)
        % (cfg.TEST.NUM_ENSEMBLE_VIEWS * cfg.TEST.NUM_SPATIAL_CROPS)
        == 0
    )
    # Create meters for multi-view testing.
    test_meter = TestMeter(
        len(test_loader.dataset)
        // (cfg.TEST.NUM_ENSEMBLE_VIEWS * cfg.TEST.NUM_SPATIAL_CROPS),
        cfg.TEST.NUM_ENSEMBLE_VIEWS * cfg.TEST.NUM_SPATIAL_CROPS,
        cfg.MODEL.NUM_CLASSES,
        len(test_loader),
        cfg.DATA.MULTI_LABEL,
        cfg.DATA.ENSEMBLE_METHOD,
    )

    # Set up writer for logging to Tensorboard format.
    if cfg.TENSORBOARD.ENABLE and tb is not None and du.is_master_proc(
        cfg.NUM_GPUS * cfg.NUM_SHARDS
    ):
        writer = tb.TensorboardWriter(cfg)
    else:
        writer = None

    # # Perform multi-view test on the entire dataset.
    test_meter = perform_test(test_loader, model, test_meter, cfg, writer)
    if writer is not None:
        writer.close()
