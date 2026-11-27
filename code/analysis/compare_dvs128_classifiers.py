"""Code-only export of the dissertation comparison notebook.

Set BENCHMARK_RUNS_ROOT and BENCHMARK_DATA_ROOT (or the specific overrides) to
external paths. Notebook outputs and stored results were not copied.
"""

# %% Source cell 2 (notebook outputs removed)
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
import warnings
from pathlib import Path
from IPython.display import display

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

# %% Source cell 3 (notebook outputs removed)
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path(os.environ.get("BENCHMARK_RUNS_ROOT", "/tmp/benchmark_runs"))
DATA_ROOT = Path(os.environ.get("BENCHMARK_DATA_ROOT", "/tmp/benchmark_data"))
EVT_ROOT = PACKAGE_ROOT / "code" / "evt_og"
TS_ROOT = PACKAGE_ROOT / "code" / "timesformer"
EVT_MODEL_DIR = Path(os.environ.get("EVT_OG_RUN_DIR", RUN_ROOT / "evt_og_dvs128"))
EVT_METRICS_CSV = EVT_MODEL_DIR / "train_log" / "version_0" / "metrics.csv"
TS_CFG = PACKAGE_ROOT / "configs" / "timesformer" / "DVS128" / "TimeSformer_divST_8x1_128_finetune.yaml"
TS_OUTPUT_DIR = Path(os.environ.get("TIMESFORMER_RUN_DIR", RUN_ROOT / "timesformer_dvs128"))
TS_STDOUT_LOG = TS_OUTPUT_DIR / "train.log"
TS_CHECKPOINT_DIR = TS_OUTPUT_DIR / "checkpoints"
TS_MANIFEST_DIR = Path(os.environ.get("TIMESFORMER_MANIFEST_DIR", DATA_ROOT / "timesformer" / "DVS128" / "manifests" / "all_samples_8f_stride4"))
RAW_ROOT = Path(os.environ.get("DVS128_DATA_ROOT", DATA_ROOT / "DVS128"))
GESTURE_MAPPING_CSV = RAW_ROOT / "gesture_mapping.csv"
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
RUN_EVT_COMPLEXITY = True
gesture_df = pd.read_csv(GESTURE_MAPPING_CSV)
CLASS_NAMES = gesture_df['action'].tolist()
DISPLAY_CLASS_NAMES = [name.strip().replace('_', ' ').title() for name in CLASS_NAMES]
print('Device:', DEVICE)
print('EvT model dir:', EVT_MODEL_DIR)
print('TimeSformer output dir:', TS_OUTPUT_DIR)


# %% Source cell 5 (notebook outputs removed)
def split_trials(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def manifest_size(path: Path) -> int:
    if not path.exists():
        return 0
    return max(0, sum(1 for _ in path.open('r')) - 1)


GB = 1024 ** 3


def files_size_gb(paths: list[Path]) -> float:
    return sum(path.stat().st_size for path in paths if path.exists() and path.is_file()) / GB


def count_with_size(count: int, size_gb: float) -> str:
    return f'{count:,} ({size_gb:.2f} GB)'


def raw_event_paths(trial_names: list[str]) -> list[Path]:
    return [RAW_DVS_SPLITS_DIR / trial_name for trial_name in trial_names]


def label_csv_path(trial_name: str) -> Path:
    return RAW_DVS_SPLITS_DIR / f'{Path(trial_name).stem}_labels.csv'


def count_labeled_gestures(trial_names: list[str]) -> int:
    total = 0
    for trial_name in trial_names:
        path = label_csv_path(trial_name)
        if path.exists():
            total += max(0, sum(1 for line in path.open() if line.strip()) - 1)
    return total


def gesture_durations_seconds(trial_names: list[str]) -> list[float]:
    durations = []
    for trial_name in trial_names:
        path = label_csv_path(trial_name)
        if not path.exists():
            continue
        labels = pd.read_csv(path)
        durations.extend(((labels['endTime_usec'] - labels['startTime_usec']) / 1_000_000.0).tolist())
    return durations


def average_gesture_duration_seconds(trial_names: list[str]) -> float:
    durations = gesture_durations_seconds(trial_names)
    return float(np.mean(durations)) if durations else np.nan


def dvs2vid_frame_paths(trial_names: list[str]) -> list[Path]:
    paths = []
    for trial_name in trial_names:
        sample_dir = DVS2VID_ROOT / Path(trial_name).stem
        paths.extend(sample_dir.glob('frame_*.png'))
    return paths


def count_dvs2vid_frames(trial_names: list[str]) -> int:
    return len(dvs2vid_frame_paths(trial_names))


def sample_duration_seconds(trial_name: str):
    timestamps_path = DVS2VID_ROOT / Path(trial_name).stem / 'timestamps.txt'
    if not timestamps_path.exists():
        return None
    timestamps = [float(line.strip()) for line in timestamps_path.read_text().splitlines() if line.strip()]
    if len(timestamps) < 2:
        return None
    return timestamps[-1] - timestamps[0]


def average_duration_seconds(trial_names: list[str]) -> float:
    durations = [sample_duration_seconds(trial_name) for trial_name in trial_names]
    durations = [duration for duration in durations if duration is not None]
    return float(np.mean(durations)) if durations else np.nan


def format_duration(seconds: float) -> str:
    return 'NaN' if np.isnan(seconds) else f'{seconds:.2f} s'


def preprocessed_evt_paths(split: str) -> list[Path]:
    split_dir = EVT_PREPROCESSED_ROOT / split
    if not split_dir.exists():
        return []
    return list(split_dir.glob('*.pckl'))


def count_preprocessed_evt_files(split: str) -> int:
    return len(preprocessed_evt_paths(split))


def clip_referenced_frame_size_gb(manifest_paths: list[Path], path_prefix: Path) -> float:
    total_bytes = 0
    for manifest_path in manifest_paths:
        if not manifest_path.exists():
            continue
        rows = pd.read_csv(manifest_path)
        for frames in rows['frames']:
            for frame_path in str(frames).split(';'):
                frame_path = frame_path.strip()
                if not frame_path:
                    continue
                path = Path(frame_path)
                if not path.is_absolute():
                    path = path_prefix / path
                if path.exists() and path.is_file():
                    total_bytes += path.stat().st_size
    return total_bytes / GB


SPLITS = ['train', 'val', 'test']
RAW_DVS_SPLITS_DIR = DEV_ROOT / 'datasets' / 'raw' / 'DVS128'
DVS2VID_ROOT = DEV_ROOT / 'datasets' / 'rpg_e2vid' / 'dvs2vid'
DVS2VID_PATH_PREFIX = DEV_ROOT / 'datasets' / 'rpg_e2vid'
EVT_PREPROCESSED_ROOT = DEV_ROOT / 'datasets' / 'evt_og' / 'DVS128' / 'clean_dataset_frames_12000'

split_trial_names = {
    split: split_trials(RAW_DVS_SPLITS_DIR / f'trials_to_{split}.txt')
    for split in SPLITS
}
all_trial_names = [trial for split in SPLITS for trial in split_trial_names[split]]

input_raw_files = pd.DataFrame([
    {
        'Split': split,
        'Events - (.aedat) files': len(split_trial_names[split]),
        'Gestures': count_labeled_gestures(split_trial_names[split]),
        'Frames - (.png) dvs2vid files': count_dvs2vid_frames(split_trial_names[split]),
    }
    for split in SPLITS
])

output_model_files = pd.DataFrame([
    {
        'Split': split,
        'EventFrames - (.pckl) files': count_preprocessed_evt_files(split),
        'Clips - (.png) 8xframe': manifest_size(TS_MANIFEST_DIR / f'{split}.csv'),
    }
    for split in SPLITS
])

input_event_total = input_raw_files['Events - (.aedat) files'].sum()
input_gesture_total = input_raw_files['Gestures'].sum()
input_frame_total = input_raw_files['Frames - (.png) dvs2vid files'].sum()
output_eventframe_total = output_model_files['EventFrames - (.pckl) files'].sum()
output_clip_total = output_model_files['Clips - (.png) 8xframe'].sum()

input_raw_files.loc['Total'] = [
    'Total',
    count_with_size(input_event_total, files_size_gb(raw_event_paths(all_trial_names))),
    f'{input_gesture_total:,}',
    count_with_size(input_frame_total, files_size_gb(dvs2vid_frame_paths(all_trial_names))),
]
input_raw_files.loc['Separator'] = ['', '', '', '']
input_raw_files.loc['Resolution'] = [
    'Resolution',
    '128 x 128',
    '128 x 128',
    '128 x 128',
]
avg_event_recording_duration = average_duration_seconds(all_trial_names)
avg_gesture_duration = average_gesture_duration_seconds(all_trial_names)
input_raw_files.loc['AvgDuration'] = [
    'AvgDuration',
    format_duration(avg_event_recording_duration),
    format_duration(avg_gesture_duration),
    '-',
]

output_model_files.loc['Total'] = [
    'Total',
    count_with_size(output_eventframe_total, files_size_gb([path for split in SPLITS for path in preprocessed_evt_paths(split)])),
    count_with_size(output_clip_total, clip_referenced_frame_size_gb([TS_MANIFEST_DIR / f'{split}.csv' for split in SPLITS], DVS2VID_PATH_PREFIX)),
]
output_model_files.loc['Separator'] = ['', '', '']
output_model_files.loc['Resolution'] = [
    'Resolution',
    'T x 128 x 128 x 2',
    '3 x 8 x 128 x 128',
]

print('Input Raw Files')
display(input_raw_files.set_index('Split'))

print('Output Preprocessed Files (Input of the Model)')
display(output_model_files.set_index('Split'))

# %% Source cell 7 (notebook outputs removed)
def load_evt_logs() -> pd.DataFrame:
    logs = pd.read_csv(EVT_METRICS_CSV)
    for i, row in logs[logs.epoch.isna()].iterrows():
        candidate = logs[(~logs.epoch.isna()) & (logs.step >= int(row.step))].epoch.min()
        logs.loc[i, 'epoch'] = candidate
    logs['epoch'] = logs['epoch'].astype(int) + 1
    return logs


def build_evt_epoch_metrics(logs: pd.DataFrame) -> pd.DataFrame:
    epoch_metrics = logs.groupby('epoch', as_index=False).first()
    metric_cols = [
        'epoch', 'lr-AdamW', 'train_loss_clf', 'train_acc', 'train_acc_top5', 'train_loss_total',
        'val_loss_clf', 'val_acc', 'val_acc_top5', 'val_loss_total'
    ]
    metric_cols = [c for c in metric_cols if c in epoch_metrics.columns]
    return epoch_metrics[metric_cols].copy()


def load_evt_training_curves(logs: pd.DataFrame) -> pd.DataFrame:
    cols = ['epoch', 'val_loss_total', 'val_acc']
    if 'val_acc_top5' in logs.columns:
        cols.append('val_acc_top5')
    val = logs[~logs['val_acc'].isna()][cols].copy()
    val['val_top1_acc'] = val['val_acc'] * 100.0
    if 'val_acc_top5' in val.columns:
        val['val_top5_acc'] = val['val_acc_top5'] * 100.0
    return val.reset_index(drop=True)


def parse_json_stats_log(path: Path) -> list[dict]:
    records = []
    for line in path.read_text().splitlines():
        if 'json_stats:' not in line:
            continue
        payload = line.split('json_stats:', 1)[1].strip()
        try:
            records.append(json.loads(payload))
        except json.JSONDecodeError:
            continue
    return records


def latest_timesformer_run(records: list[dict]) -> list[dict]:
    test_final_idx = [i for i, r in enumerate(records) if r.get('split') == 'test_final']
    if not test_final_idx:
        raise RuntimeError('No test_final record found in TimeSformer stdout.log')
    end = test_final_idx[-1]
    start = test_final_idx[-2] + 1 if len(test_final_idx) > 1 else 0
    return records[start : end + 1]


def load_timesformer_curves(run_records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    train_epoch = pd.DataFrame([r for r in run_records if r.get('_type') == 'train_epoch'])
    val_epoch = pd.DataFrame([r for r in run_records if r.get('_type') == 'val_epoch'])
    test_final = next(r for r in reversed(run_records) if r.get('split') == 'test_final')

    if not train_epoch.empty:
        train_epoch['epoch_idx'] = train_epoch['epoch'].str.split('/').str[0].astype(int)
        train_epoch['train_top1_acc'] = 1.0 - train_epoch['top1_err'].astype(float) / 100.0
        train_epoch['train_top5_acc'] = 1.0 - train_epoch['top5_err'].astype(float) / 100.0
        train_epoch['gpu_mem_gb'] = train_epoch['gpu_mem'].str.rstrip('G').astype(float)

    if not val_epoch.empty:
        val_epoch['epoch_idx'] = val_epoch['epoch'].str.split('/').str[0].astype(int)
        val_epoch['val_top1_acc'] = 1.0 - val_epoch['top1_err'].astype(float) / 100.0
        val_epoch['val_top5_acc'] = 1.0 - val_epoch['top5_err'].astype(float) / 100.0
        val_epoch['gpu_mem_gb'] = val_epoch['gpu_mem'].str.rstrip('G').astype(float)
        if 'loss' in val_epoch.columns:
            val_epoch['loss'] = val_epoch['loss'].astype(float)

    timesformer_metrics = pd.DataFrame()
    if not train_epoch.empty or not val_epoch.empty:
        train_cols = ['epoch_idx', 'loss', 'train_top1_acc', 'train_top5_acc', 'gpu_mem_gb']
        train_cols = [c for c in train_cols if c in train_epoch.columns]
        val_cols = ['epoch_idx', 'loss', 'val_top1_acc', 'val_top5_acc', 'gpu_mem_gb']
        val_cols = [c for c in val_cols if c in val_epoch.columns]
        train_view = train_epoch[train_cols].rename(columns={'epoch_idx': 'epoch', 'loss': 'train_loss', 'gpu_mem_gb': 'train_gpu_mem_gb'}) if train_cols else pd.DataFrame()
        val_view = val_epoch[val_cols].rename(columns={'epoch_idx': 'epoch', 'loss': 'val_loss', 'gpu_mem_gb': 'val_gpu_mem_gb'}) if val_cols else pd.DataFrame()
        if not train_view.empty and not val_view.empty:
            timesformer_metrics = pd.merge(train_view, val_view, on='epoch', how='outer')
        elif not train_view.empty:
            timesformer_metrics = train_view.copy()
        else:
            timesformer_metrics = val_view.copy()
        if 'epoch' in timesformer_metrics.columns:
            timesformer_metrics = timesformer_metrics.sort_values('epoch').reset_index(drop=True)

    return train_epoch, val_epoch, test_final, timesformer_metrics


evt_logs = load_evt_logs()
evt_epoch_metrics = build_evt_epoch_metrics(evt_logs)
evt_val_curve = load_evt_training_curves(evt_logs)

ts_all_records = parse_json_stats_log(TS_STDOUT_LOG)
ts_run_records = latest_timesformer_run(ts_all_records)
ts_train_epoch, ts_val_epoch, ts_test_final, ts_epoch_metrics = load_timesformer_curves(ts_run_records)

print('Trainning Metrics for EvT-OG on DVS128')
display(evt_epoch_metrics)

fig, axes = plt.subplots(1, 2, figsize=(16, 5), dpi=140)
axes[0].plot(evt_epoch_metrics['epoch'], evt_epoch_metrics['train_acc'], label='Training accuracy', color='tab:green', linewidth=2)
axes[0].plot(evt_epoch_metrics['epoch'], evt_epoch_metrics['val_acc'], label='Validation accuracy', color='tab:red', linewidth=2)
axes[0].set_title('EvT-OG on DVS128: Training vs Validation Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].grid(alpha=0.3)
axes[0].legend()
axes[1].plot(evt_epoch_metrics['epoch'], evt_epoch_metrics['train_loss_total'], label='Training loss', color='tab:blue', linewidth=2)
axes[1].plot(evt_epoch_metrics['epoch'], evt_epoch_metrics['val_loss_total'], label='Validation loss', color='tab:orange', linewidth=2)
axes[1].set_title('EvT-OG on DVS128: Training vs Validation Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].grid(alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.show()

print('Trainning Metrics for Timesformer on DVS128')
ts_epoch_metrics_display = ts_epoch_metrics.drop(columns=['train_gpu_mem_gb', 'val_gpu_mem_gb'], errors='ignore')
if len(ts_epoch_metrics_display) > 10:
    separator = pd.DataFrame([{col: '...' for col in ts_epoch_metrics_display.columns}])
    ts_epoch_metrics_preview = pd.concat([
        ts_epoch_metrics_display.head(5),
        separator,
        ts_epoch_metrics_display.tail(5)
    ], ignore_index=True)
else:
    ts_epoch_metrics_preview = ts_epoch_metrics_display.copy()
display(ts_epoch_metrics_preview)

fig, axes = plt.subplots(1, 2, figsize=(16, 5), dpi=140)
axes[0].plot(ts_epoch_metrics['epoch'], ts_epoch_metrics['train_top1_acc'], label='Training accuracy', color='tab:green', linewidth=2)
axes[0].plot(ts_epoch_metrics['epoch'], ts_epoch_metrics['val_top1_acc'], label='Validation accuracy', color='tab:red', linewidth=2)
axes[0].set_title('TimeSformer on DVS128: Training vs Validation Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].grid(alpha=0.3)
axes[0].legend()
axes[1].plot(ts_epoch_metrics['epoch'], ts_epoch_metrics['train_loss'], label='Training loss', color='tab:blue', linewidth=2)
axes[1].plot(ts_epoch_metrics['epoch'], ts_epoch_metrics['val_loss'], label='Validation loss', color='tab:orange', linewidth=2)
axes[1].set_title('TimeSformer on DVS128: Training vs Validation Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].grid(alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.show()

# %% Source cell 9 (notebook outputs removed)
def _push_path(path: Path):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def evaluate_evt_split(split: str, device: str = DEVICE, run_complexity: bool = False) -> dict:
    cwd = Path.cwd()
    os.chdir(EVT_ROOT)
    _push_path(EVT_ROOT)
    try:
        import evaluation_utils as evt_utils
        from trainer import EvNetModel
        from data_generation import Event_DataModule

        all_params = json.loads((EVT_MODEL_DIR / 'all_params.json').read_text())
        path_weights = evt_utils.get_best_weigths(str(EVT_MODEL_DIR), 'val_acc', 'max')
        model = EvNetModel.load_from_checkpoint(
            path_weights,
            map_location=torch.device('cpu'),
            **all_params,
        ).eval().to(device)

        data_params = dict(all_params['data_params'])
        data_params['batch_size'] = 1
        data_params['pin_memory'] = False
        data_params['sample_repetitions'] = 1
        dm = Event_DataModule(**data_params)
        dm.data_folder = str(DEV_ROOT / 'datasets' / 'evt_og' / 'DVS128' / 'clean_dataset_frames_12000') + '/'
        dl = dm.test_dataloader() if split == 'test' else dm.val_dataloader()

        y_true, y_pred, top5_hits = [], [], []
        times_ms = []
        complexity_flops = []
        complexity_active = []

        if torch.cuda.is_available() and device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()

        if run_complexity:
            from ptflops import get_model_complexity_info

        with torch.no_grad():
            for polarity, pixels, labels in dl:
                if polarity is None:
                    continue
                polarity = polarity.to(device)
                pixels = pixels.to(device)
                labels = labels.to(device)

                if torch.cuda.is_available() and device.startswith('cuda'):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _, logits = model(polarity, pixels)
                if torch.cuda.is_available() and device.startswith('cuda'):
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0 / len(polarity))

                top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices[0].tolist()
                y_true.append(int(labels[0].cpu()))
                y_pred.append(int(logits.argmax(dim=1)[0].cpu()))
                top5_hits.append(int(labels[0].cpu()) in top5)

                if run_complexity:
                    for ts in range(len(polarity)):
                        mask = polarity[ts:ts+1].sum(-1).sum(0).sum(0) != 0
                        num_patches = int(mask.sum().cpu())
                        pol_t = polarity[ts:ts+1][:, :, mask, :]
                        pix_t = pixels[ts:ts+1][:, :, mask, :]
                        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                            macs, _ = get_model_complexity_info(
                                model.backbone,
                                ({'kv': pol_t, 'pixels': pix_t},),
                                input_constructor=lambda x: x[0],
                                as_strings=False,
                                print_per_layer_stat=False,
                                verbose=False,
                            )
                        complexity_flops.append(2 * macs)
                        complexity_active.append(num_patches)

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(DISPLAY_CLASS_NAMES))), normalize='true')
        peak_gpu_mem_gb = None
        if torch.cuda.is_available() and device.startswith('cuda'):
            peak_gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        return {
            'model': 'EvT-OG',
            'split': split,
            'top1_acc': 100.0 * np.mean(np.array(y_true) == np.array(y_pred)),
            'top5_acc': 100.0 * np.mean(top5_hits),
            'confusion_matrix': pd.DataFrame(cm, index=DISPLAY_CLASS_NAMES, columns=DISPLAY_CLASS_NAMES),
            'latency_ms': float(np.mean(times_ms)),
            'peak_gpu_mem_gb': peak_gpu_mem_gb,
            'params_m': sum(p.numel() for p in model.parameters()) / 1e6,
            'flops_g': float(np.mean(complexity_flops) * 1e-9) if complexity_flops else np.nan,
            'activated_patches': float(np.mean(complexity_active)) if complexity_active else np.nan,
        }
    finally:
        os.chdir(cwd)


def evaluate_timesformer_split(split: str, device: str = DEVICE) -> dict:
    cwd = Path.cwd()
    os.chdir(TS_ROOT)
    _push_path(TS_ROOT)
    try:
        from timesformer.config.defaults import get_cfg
        from timesformer.datasets import loader
        from timesformer.models import build_model
        import timesformer.utils.checkpoint as cu

        cfg = get_cfg()
        cfg.merge_from_file(str(TS_CFG))
        cfg.DATA.PATH_TO_DATA_DIR = str(TS_MANIFEST_DIR)
        cfg.DATA.PATH_PREFIX = str(DEV_ROOT / 'datasets' / 'rpg_e2vid')
        cfg.OUTPUT_DIR = str(TS_OUTPUT_DIR)
        cfg.TRAIN.ENABLE = False
        cfg.TEST.ENABLE = True
        cfg.NUM_GPUS = 1 if torch.cuda.is_available() and device.startswith('cuda') else 0
        checkpoint_path = TS_CHECKPOINT_DIR / 'checkpoint_best.pyth'
        if not checkpoint_path.exists():
            checkpoint_path = TS_CHECKPOINT_DIR / 'checkpoint_last.pyth'
        cfg.TEST.CHECKPOINT_FILE_PATH = str(checkpoint_path)

        model = build_model(cfg)
        cu.load_checkpoint(str(checkpoint_path), model, data_parallel=False)
        data_loader = loader.construct_loader(cfg, split)

        preds_all, labels_all, batch_times_ms = [], [], []
        if cfg.NUM_GPUS:
            torch.cuda.reset_peak_memory_stats()

        model.eval()
        with torch.no_grad():
            for inputs, labels, _, _ in data_loader:
                if cfg.NUM_GPUS:
                    inputs = inputs.cuda(non_blocking=True)
                    labels = labels.cuda(non_blocking=True)
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                preds = model(inputs)
                if cfg.NUM_GPUS:
                    torch.cuda.synchronize()
                batch_times_ms.append((time.perf_counter() - t0) * 1000.0)
                preds_all.append(preds.detach().cpu())
                labels_all.append(labels.detach().cpu())

        preds_all = torch.cat(preds_all)
        labels_all = torch.cat(labels_all)
        top1 = (preds_all.argmax(dim=1) == labels_all).float().mean().item() * 100.0
        top5 = (
            preds_all.topk(min(5, preds_all.shape[1]), dim=1).indices == labels_all.unsqueeze(1)
        ).any(dim=1).float().mean().item() * 100.0
        cm = confusion_matrix(
            labels_all.numpy(),
            preds_all.argmax(dim=1).numpy(),
            labels=list(range(len(DISPLAY_CLASS_NAMES))),
            normalize='true',
        )

        peak_gpu_mem_gb = None
        if cfg.NUM_GPUS:
            peak_gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        return {
            'model': 'TimeSformer',
            'split': split,
            'top1_acc': top1,
            'top5_acc': top5,
            'confusion_matrix': pd.DataFrame(cm, index=DISPLAY_CLASS_NAMES, columns=DISPLAY_CLASS_NAMES),
            'latency_ms': float(np.mean(batch_times_ms) / cfg.TEST.BATCH_SIZE),
            'peak_gpu_mem_gb': peak_gpu_mem_gb,
            'params_m': sum(p.numel() for p in model.parameters()) / 1e6,
            'flops_g': np.nan,
            'activated_patches': np.nan,
            'checkpoint_path': str(checkpoint_path),
        }
    finally:
        os.chdir(cwd)

# %% Source cell 11 (notebook outputs removed)
if 'evt_test_eval' not in globals():
    evt_test_eval = evaluate_evt_split('test', run_complexity=RUN_EVT_COMPLEXITY)
else:
    print('Using existing evt_test_eval from notebook memory')

if 'ts_test_eval' not in globals():
    ts_test_eval = evaluate_timesformer_split('test')
else:
    print('Using existing ts_test_eval from notebook memory')

print('Post-hoc evaluation objects are ready: evt_test_eval, ts_test_eval')

# %% Source cell 12 (notebook outputs removed)
ts_training_state_path = TS_OUTPUT_DIR / 'training_state.json'
ts_training_state = json.loads(ts_training_state_path.read_text()) if ts_training_state_path.exists() else {}
ts_best_val_stats = ts_training_state.get('best_val_stats', {})

evt_epochs_trained = int(evt_epoch_metrics['epoch'].max())
evt_checkpoint_epoch = int(evt_epoch_metrics.loc[evt_epoch_metrics['val_acc'].astype(float).idxmax(), 'epoch'])
evt_best_val_acc = float(evt_epoch_metrics['val_acc'].max()) * 100.0
evt_best_train_acc = float(evt_epoch_metrics['train_acc'].max()) * 100.0

ts_epochs_trained = int(ts_epoch_metrics['epoch'].max())
ts_checkpoint_epoch = int(ts_training_state.get('best_epoch', ts_epoch_metrics.loc[ts_epoch_metrics['val_top1_acc'].astype(float).idxmax(), 'epoch']))
ts_best_val_acc = 100.0 - float(ts_best_val_stats['top1_err']) if 'top1_err' in ts_best_val_stats else float(ts_epoch_metrics['val_top1_acc'].max()) * 100.0
ts_best_train_acc = float(ts_epoch_metrics['train_top1_acc'].max()) * 100.0

fair_test_df = pd.DataFrame([
    {
        'Model': evt_test_eval['model'],
        'Training mode': 'Evaluate DVS checkpoint',
        'Test Top-1 acc (%)': evt_test_eval['top1_acc'],
        'Test Top-5 acc (%)': evt_test_eval['top5_acc'],
        'Epochs trained': evt_epochs_trained,
        'Checkpoint epoch': evt_checkpoint_epoch,
        'Best val acc (%)': evt_best_val_acc,
        'Best train acc (%)': evt_best_train_acc,
    },
    {
        'Model': ts_test_eval['model'],
        'Training mode': 'Fine-tuned from SSv2 checkpoint',
        'Test Top-1 acc (%)': ts_test_eval['top1_acc'],
        'Test Top-5 acc (%)': ts_test_eval['top5_acc'],
        'Epochs trained': ts_epochs_trained,
        'Checkpoint epoch': ts_checkpoint_epoch,
        'Best val acc (%)': ts_best_val_acc,
        'Best train acc (%)': ts_best_train_acc,
    },
])

metric_cols = [
    'Test Top-1 acc (%)',
    'Test Top-5 acc (%)',
    'Best val acc (%)',
    'Best train acc (%)',
]
fair_test_df[metric_cols] = fair_test_df[metric_cols].round(2)

print('Post-hoc Test Evaluation Comparison on DVS128')
display(fair_test_df)

# %% Source cell 14 (notebook outputs removed)
fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=140)

for ax, title, cm_df in [
    (axes[0], 'EvT-OG Test Confusion Matrix', evt_test_eval['confusion_matrix']),
    (axes[1], 'TimeSformer Test Confusion Matrix', ts_test_eval['confusion_matrix']),
]:
    im = ax.imshow(cm_df.values, cmap='viridis', norm=colors.PowerNorm(gamma=0.5, vmin=0.0, vmax=1.0))
    ax.set_title(title)
    ax.set_xticks(range(len(cm_df.columns)))
    ax.set_yticks(range(len(cm_df.index)))
    ax.set_xticklabels(cm_df.columns, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(cm_df.index, fontsize=8)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('True class')
    ax.set_aspect('equal')

fig.subplots_adjust(right=0.90, wspace=0.35)
cbar_ax = fig.add_axes([0.92, 0.16, 0.015, 0.68])
fig.colorbar(im, cax=cbar_ax)
plt.show()

# %% Source cell 16 (notebook outputs removed)
per_class_df = pd.DataFrame({
    'class': DISPLAY_CLASS_NAMES,
    'EvT recall (%)': np.diag(evt_test_eval['confusion_matrix'].values) * 100.0,
    'TimeSformer recall (%)': np.diag(ts_test_eval['confusion_matrix'].values) * 100.0,
})
per_class_df['EvT minus TimeSformer (pp)'] = per_class_df['EvT recall (%)'] - per_class_df['TimeSformer recall (%)']
per_class_display_df = per_class_df.sort_values('EvT minus TimeSformer (pp)', ascending=False).reset_index(drop=True)
numeric_cols = ['EvT recall (%)', 'TimeSformer recall (%)', 'EvT minus TimeSformer (pp)']
per_class_display_df[numeric_cols] = per_class_display_df[numeric_cols].round(2)
display(per_class_display_df)

# %% Source cell 18 (notebook outputs removed)
evt_all_params = json.loads((EVT_MODEL_DIR / 'all_params.json').read_text())
evt_train_batch_size = evt_all_params['data_params'].get('batch_size')
evt_train_workers = evt_all_params['data_params'].get('workers')

ts_training_log = TS_STDOUT_LOG if TS_STDOUT_LOG.exists() else TS_OUTPUT_DIR / 'train.log'
ts_training_records = latest_timesformer_run(parse_json_stats_log(ts_training_log))
ts_train_iter_records = [r for r in ts_training_records if r.get('_type') == 'train_iter']

def parse_log_timestamp(line: str):
    if not line.startswith('['):
        return None
    try:
        return pd.to_datetime(line[1:15], format='%m/%d %H:%M:%S')
    except Exception:
        return None


def timesformer_wall_clock_train_time(log_path: Path) -> str:
    if not log_path.exists():
        return 'NaN'
    start_time = None
    end_time = None
    for line in log_path.read_text().splitlines():
        if 'Train with config' in line and start_time is None:
            start_time = parse_log_timestamp(line)
        if 'Early stopping triggered' in line:
            end_time = parse_log_timestamp(line)
    if start_time is None or end_time is None:
        return 'NaN'
    if end_time < start_time:
        end_time = end_time + pd.Timedelta(days=1)
    delta = end_time - start_time
    total_minutes = int(round(delta.total_seconds() / 60.0))
    hours, minutes = divmod(total_minutes, 60)
    return f'{hours}h {minutes:02d}min'


ts_time_to_train = timesformer_wall_clock_train_time(ts_training_log)
ts_train_gpu_values = [
    float(r['gpu_mem'].rstrip('G'))
    for r in ts_train_iter_records
    if isinstance(r.get('gpu_mem'), str) and r['gpu_mem'].endswith('G')
]
ts_peak_train_gpu_mem_gb = max(ts_train_gpu_values) if ts_train_gpu_values else np.nan

ts_train_batch_size = 4
ts_train_workers = 0

resource_df = pd.DataFrame([
    {
        'Model': 'EvT-OG',
        'Params (M)': evt_test_eval['params_m'],
        'Latency on test (ms)': evt_test_eval['latency_ms'],
        'GPU on test (GB)': evt_test_eval['peak_gpu_mem_gb'],
        'GPU on training (GB)': np.nan,
        'Batch size on training': evt_train_batch_size,
        'Nr workers on training': evt_train_workers,
        'Time to train': np.nan,
    },
    {
        'Model': 'TimeSformer',
        'Params (M)': ts_test_eval['params_m'],
        'Latency on test (ms)': ts_test_eval['latency_ms'],
        'GPU on test (GB)': ts_test_eval['peak_gpu_mem_gb'],
        'GPU on training (GB)': ts_peak_train_gpu_mem_gb,
        'Batch size on training': ts_train_batch_size,
        'Nr workers on training': ts_train_workers,
        'Time to train': ts_time_to_train,
    },
])
resource_display_df = resource_df.copy()
resource_display_cols = ['Latency on test (ms)', 'GPU on test (GB)']
resource_display_df[resource_display_cols] = resource_display_df[resource_display_cols].round(2)
display(resource_display_df)
