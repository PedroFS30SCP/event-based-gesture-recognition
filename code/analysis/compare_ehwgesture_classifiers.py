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

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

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
EVT_MODEL_DIR = Path(os.environ.get("EVT_OG_RUN_DIR", RUN_ROOT / "evt_og_ehwgesture"))
EVT_METRICS_CSV = EVT_MODEL_DIR / "train_log" / "version_0" / "metrics.csv"
if not EVT_METRICS_CSV.exists():
    EVT_METRICS_CSV = EVT_MODEL_DIR / "train_log" / "final_version" / "metrics.csv"
EVT_STATS_JSON = EVT_MODEL_DIR / "stats_test_ehwgesture.json"
TS_CFG = PACKAGE_ROOT / "configs" / "timesformer" / "EHWGesture" / "TimeSformer_divST_8x1_224_finetune.yaml"
TS_OUTPUT_DIR = Path(os.environ.get("TIMESFORMER_RUN_DIR", RUN_ROOT / "timesformer_ehwgesture"))
TS_STDOUT_LOG = TS_OUTPUT_DIR / "train.log"
TS_CHECKPOINT_DIR = TS_OUTPUT_DIR / "checkpoints"
TS_MANIFEST_DIR = Path(os.environ.get("TIMESFORMER_MANIFEST_DIR", DATA_ROOT / "timesformer" / "EHWGesture" / "manifests" / "all_samples_crop_8f_stride4"))
TS_FRAME_ROOT = Path(os.environ.get("TIMESFORMER_FRAME_ROOT", DATA_ROOT / "timesformer" / "EHWGesture" / "crop_frames_224"))
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
RUN_EVT_COMPLEXITY = True
CLASS_NAMES = ['FT', 'OC', 'PS', 'NOSE', 'TR']
DISPLAY_CLASS_NAMES = ['Finger tapping', 'Hand opening/closing', 'Pronation-supination', 'Finger-to-nose', 'Tremor arm extension']
CLASS_NAME_MAP = dict(zip(CLASS_NAMES, DISPLAY_CLASS_NAMES))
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


def ehw_class_from_trial_code(trial_code: str) -> str:
    if trial_code.startswith('NOSE'):
        return 'NOSE'
    return trial_code[:2]


def ehw_raw_event_path(sample_id: str) -> Path:
    subject, side, trial_code = sample_id.split('_', 2)
    return EHW_EVENT_ROOT / subject / f'{subject}_{side}' / ehw_class_from_trial_code(trial_code) / f'dvSave_{trial_code}.aedat4'


def ehw_raw_video_path(sample_id: str, camera: str = 'master') -> Path:
    subject, side, trial_code = sample_id.split('_', 2)
    side_title = side.title()
    return EHW_KINECT_ROOT / subject / side_title / 'rgb' / f'Prova_{trial_code}' / f'{camera}_{trial_code}.mp4'


def count_raw_event_files(trial_names: list[str]) -> int:
    return sum(1 for sample_id in trial_names if ehw_raw_event_path(sample_id).exists())


def count_raw_video_files(trial_names: list[str], camera: str = 'master') -> int:
    return sum(1 for sample_id in trial_names if ehw_raw_video_path(sample_id, camera=camera).exists())


def all_raw_event_paths() -> list[Path]:
    return list(EHW_EVENT_ROOT.rglob('*.aedat4'))


def split_master_video_paths(trial_names: list[str]) -> list[Path]:
    return [ehw_raw_video_path(sample_id, camera='master') for sample_id in trial_names]


def crop_frame_paths(trial_names: list[str]) -> list[Path]:
    paths = []
    for sample_id in trial_names:
        subject, side, _ = sample_id.split('_', 2)
        sample_dir = EHW_CROP_FRAMES_ROOT / subject / side.title() / sample_id
        paths.extend(sample_dir.glob('frame_*.png'))
    return paths


def count_crop_frame_files(trial_names: list[str]) -> int:
    return len(crop_frame_paths(trial_names))


def sample_duration_seconds(sample_id: str):
    subject, side, _ = sample_id.split('_', 2)
    timestamps_path = EHW_CROP_FRAMES_ROOT / subject / side.title() / sample_id / 'timestamps.txt'
    if not timestamps_path.exists():
        return None
    timestamps = [float(line.strip()) for line in timestamps_path.read_text().splitlines() if line.strip()]
    if len(timestamps) < 2:
        return None
    return timestamps[-1] - timestamps[0]


def average_duration_seconds(trial_names: list[str]) -> float:
    durations = [sample_duration_seconds(sample_id) for sample_id in trial_names]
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
RAW_EHW_SPLITS_DIR = DEV_ROOT / 'datasets' / 'raw' / 'EHWGesture'
EHW_EVENT_ROOT = RAW_EHW_SPLITS_DIR / 'DataEvent'
EHW_KINECT_ROOT = RAW_EHW_SPLITS_DIR / 'DataKinects'
EVT_PREPROCESSED_ROOT = DEV_ROOT / 'datasets' / 'evt_og' / 'EHWGesture' / '160x120' / 'clean_dataset_frames_12000'
EHW_CROP_FRAMES_ROOT = DEV_ROOT / 'datasets' / 'timesformer' / 'EHWGesture' / 'crop_frames_224'
EHW_TS_MANIFEST_DIR = DEV_ROOT / 'datasets' / 'timesformer' / 'EHWGesture' / 'manifests' / 'all_samples_crop_8f_stride4'

split_trial_names = {
    split: split_trials(RAW_EHW_SPLITS_DIR / f'trials_to_{split}.txt')
    for split in SPLITS
}
all_trial_names = [trial for split in SPLITS for trial in split_trial_names[split]]

input_raw_files = pd.DataFrame([
    {
        'Split': split,
        'Events/Gestures - (.aedat4) files': len(split_trial_names[split]),
        'Videos - (.mp4) master files': len(split_trial_names[split]),
        'Frames - (.png) crop files': count_crop_frame_files(split_trial_names[split]),
    }
    for split in SPLITS
])

output_model_files = pd.DataFrame([
    {
        'Split': split,
        'EventFrames - (.pckl) files': count_preprocessed_evt_files(split),
        'Clips - (.png) 8xframe': manifest_size(EHW_TS_MANIFEST_DIR / f'{split}.csv'),
    }
    for split in SPLITS
])

input_event_total = sum(len(split_trial_names[split]) for split in SPLITS)
input_video_total = sum(len(split_trial_names[split]) for split in SPLITS)
input_frame_total = sum(count_crop_frame_files(split_trial_names[split]) for split in SPLITS)
output_eventframe_total = sum(count_preprocessed_evt_files(split) for split in SPLITS)
output_clip_total = sum(manifest_size(EHW_TS_MANIFEST_DIR / f'{split}.csv') for split in SPLITS)

input_raw_files.loc['Total'] = [
    'Total',
    count_with_size(input_event_total, files_size_gb(all_raw_event_paths())),
    count_with_size(input_video_total, files_size_gb(split_master_video_paths(all_trial_names))),
    count_with_size(input_frame_total, files_size_gb(crop_frame_paths(all_trial_names))),
]
input_raw_files.loc['Separator'] = ['', '', '', '']
input_raw_files.loc['Resolution'] = [
    'Resolution',
    '240 x 320',
    '1920 x 1080',
    '224 x 224',
]
avg_input_duration = average_duration_seconds(all_trial_names)
input_raw_files.loc['AvgDuration'] = [
    'AvgDuration',
    format_duration(avg_input_duration),
    format_duration(avg_input_duration),
    '-',
]
output_model_files.loc['Total'] = [
    'Total',
    count_with_size(output_eventframe_total, files_size_gb([path for split in SPLITS for path in preprocessed_evt_paths(split)])),
    count_with_size(output_clip_total, clip_referenced_frame_size_gb([EHW_TS_MANIFEST_DIR / f'{split}.csv' for split in SPLITS], EHW_CROP_FRAMES_ROOT)),
]
output_model_files.loc['Separator'] = ['', '', '']
output_model_files.loc['Resolution'] = [
    'Resolution',
    'T x 120 x 160 x 2',
    '3 x 8 x 224 x 224',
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


def parse_json_stats_log(path: Path) -> list:
    records = []
    if not path.exists():
        return records
    for line in path.read_text().splitlines():
        if 'json_stats:' not in line:
            continue
        payload = line.split('json_stats:', 1)[1].strip()
        try:
            records.append(json.loads(payload))
        except json.JSONDecodeError:
            continue
    return records


def latest_timesformer_run(records: list) -> list:
    test_final_idx = [i for i, r in enumerate(records) if r.get('split') == 'test_final']
    if not test_final_idx:
        return records
    end = test_final_idx[-1]
    start = test_final_idx[-2] + 1 if len(test_final_idx) > 1 else 0
    return records[start : end + 1]


def load_timesformer_curves(run_records: list):
    train_epoch = pd.DataFrame([r for r in run_records if r.get('_type') == 'train_epoch'])
    val_epoch = pd.DataFrame([r for r in run_records if r.get('_type') == 'val_epoch'])
    test_final = next((r for r in reversed(run_records) if r.get('split') == 'test_final'), {})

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

ts_all_records = parse_json_stats_log(TS_STDOUT_LOG)
ts_run_records = latest_timesformer_run(ts_all_records)
ts_train_epoch, ts_val_epoch, ts_test_final, ts_epoch_metrics = load_timesformer_curves(ts_run_records)

print('Training Metrics for EvT-OG on EHWGesture')
display(evt_epoch_metrics)

fig, axes = plt.subplots(1, 2, figsize=(16, 5), dpi=140)
axes[0].plot(evt_epoch_metrics['epoch'], evt_epoch_metrics['train_acc'], label='Training accuracy', color='tab:green', linewidth=2)
axes[0].plot(evt_epoch_metrics['epoch'], evt_epoch_metrics['val_acc'], label='Validation accuracy', color='tab:red', linewidth=2)
axes[0].set_title('EvT-OG on EHWGesture: Training vs Validation Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].grid(alpha=0.3)
axes[0].legend()
axes[1].plot(evt_epoch_metrics['epoch'], evt_epoch_metrics['train_loss_total'], label='Training loss', color='tab:blue', linewidth=2)
axes[1].plot(evt_epoch_metrics['epoch'], evt_epoch_metrics['val_loss_total'], label='Validation loss', color='tab:orange', linewidth=2)
axes[1].set_title('EvT-OG on EHWGesture: Training vs Validation Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].grid(alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.show()

print('Training Metrics for TimeSformer on EHWGesture')
display(ts_epoch_metrics)

if not ts_epoch_metrics.empty:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), dpi=140)
    axes[0].plot(ts_epoch_metrics['epoch'], ts_epoch_metrics['train_top1_acc'], label='Training accuracy', color='tab:green', linewidth=2)
    axes[0].plot(ts_epoch_metrics['epoch'], ts_epoch_metrics['val_top1_acc'], label='Validation accuracy', color='tab:red', linewidth=2)
    axes[0].set_title('TimeSformer on EHWGesture: Training vs Validation Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(ts_epoch_metrics['epoch'], ts_epoch_metrics['train_loss'], label='Training loss', color='tab:blue', linewidth=2)
    axes[1].plot(ts_epoch_metrics['epoch'], ts_epoch_metrics['val_loss'], label='Validation loss', color='tab:orange', linewidth=2)
    axes[1].set_title('TimeSformer on EHWGesture: Training vs Validation Loss')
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
        from trainer_ehwgesture import EvNetModel, get_best_weights
        from data_generation_ehwgesture import Event_DataModule

        all_params = json.loads((EVT_MODEL_DIR / 'all_params.json').read_text())
        path_weights = get_best_weights(str(EVT_MODEL_DIR), 'val_acc', 'max')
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
        dl = dm.test_dataloader() if split == 'test' else dm.val_dataloader()

        y_true, y_pred, top5_hits = [], [], []
        times_ms = []
        complexity_flops = []
        complexity_patches = []
        peak_gpu_mem_gb = None

        if device.startswith('cuda') and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        for polarity, pixels, labels in dl:
            if polarity is None:
                continue
            polarity, pixels, labels = polarity.to(device), pixels.to(device), labels.to(device)
            start_evt = torch.cuda.Event(enable_timing=True) if device.startswith('cuda') and torch.cuda.is_available() else None
            end_evt = torch.cuda.Event(enable_timing=True) if start_evt is not None else None

            if start_evt is not None:
                start_evt.record()
            else:
                wall_t0 = time.time()

            with torch.no_grad():
                _, clf_logits = model(polarity, pixels)

            if end_evt is not None:
                end_evt.record()
                torch.cuda.synchronize()
                elapsed_ms = start_evt.elapsed_time(end_evt)
            else:
                elapsed_ms = (time.time() - wall_t0) * 1000.0
            times_ms.append(float(elapsed_ms / max(1, len(polarity))))

            preds = clf_logits.argmax(dim=-1)
            top5 = torch.topk(clf_logits, k=min(5, clf_logits.shape[-1]), dim=-1).indices
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            top5_hits.extend(top5.eq(labels.unsqueeze(-1)).any(dim=-1).float().cpu().tolist())

            if run_complexity:
                try:
                    from ptflops import get_model_complexity_info
                    for ts in range(len(polarity)):
                        mask = polarity[ts:ts+1].sum(-1).sum(0).sum(0) != 0
                        if mask.sum() == 0:
                            continue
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
                        complexity_flops.append(float(2 * macs))
                        complexity_patches.append(int(mask.sum().item()))
                except Exception:
                    pass

        if device.startswith('cuda') and torch.cuda.is_available():
            peak_gpu_mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

        class_mapping = {i: name for i, name in enumerate(CLASS_NAMES)}
        y_true_cm = [class_mapping[int(i)] for i in y_true]
        y_pred_cm = [class_mapping[int(i)] for i in y_pred]
        labels_cm = CLASS_NAMES
        cm = confusion_matrix(y_true_cm, y_pred_cm, normalize='true', labels=labels_cm)
        df_cm = pd.DataFrame(cm, index=labels_cm, columns=labels_cm)

        return {
            'model': 'EvT-OG',
            'split': split,
            'top1_acc': float(np.mean(np.array(y_true) == np.array(y_pred)) * 100.0),
            'top5_acc': float(np.mean(top5_hits) * 100.0),
            'latency_ms': float(np.mean(times_ms)) if times_ms else None,
            'peak_gpu_mem_gb': None if peak_gpu_mem_gb is None else float(peak_gpu_mem_gb),
            'confusion_matrix': df_cm,
            'params_m': float(sum(p.numel() for p in model.parameters()) / 1_000_000),
            'flops_g': None if not complexity_flops else float(np.mean(complexity_flops) * 1e-9),
            'activated_patches': None if not complexity_patches else float(np.mean(complexity_patches)),
        }
    finally:
        os.chdir(cwd)



def load_timesformer_test_final(log_path: Path) -> dict:
    """Load the official TimeSformer test_final metrics from tools/test_net.py logs."""
    if not log_path.exists():
        return {}
    final_stats = {}
    for line in log_path.read_text().splitlines():
        if 'json_stats:' not in line:
            continue
        payload = line.split('json_stats:', 1)[1].strip()
        try:
            record = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if record.get('split') == 'test_final':
            final_stats = record
    return final_stats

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
        cfg.DATA.PATH_PREFIX = str(TS_FRAME_ROOT)
        cfg.OUTPUT_DIR = str(TS_OUTPUT_DIR)
        cfg.TRAIN.ENABLE = False
        cfg.TEST.ENABLE = True
        cfg.TEST.BATCH_SIZE = 4
        cfg.DATA_LOADER.NUM_WORKERS = 2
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
            labels=list(range(len(CLASS_NAMES))),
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
            'latency_ms': float(np.mean(batch_times_ms) / cfg.TEST.BATCH_SIZE),
            'peak_gpu_mem_gb': peak_gpu_mem_gb,
            'confusion_matrix': pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES),
            'params_m': float(sum(p.numel() for p in model.parameters()) / 1_000_000),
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


ts_official_test = load_timesformer_test_final(TS_OUTPUT_DIR / 'test_best_stdout.log')
if ts_official_test:
    ts_test_eval.setdefault('posthoc_top1_acc', ts_test_eval['top1_acc'])
    ts_test_eval.setdefault('posthoc_top5_acc', ts_test_eval['top5_acc'])
    ts_test_eval['top1_acc'] = float(ts_official_test['top1_acc'])
    ts_test_eval['top5_acc'] = float(ts_official_test['top5_acc'])
    ts_test_eval['official_test_log'] = str(TS_OUTPUT_DIR / 'test_best_stdout.log')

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
        'Training mode': 'Fine-tuned DVS checkpoint',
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

print('Post-hoc Test Evaluation Comparison on EHWGesture')
display(fair_test_df)

# %% Source cell 14 (notebook outputs removed)
fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=140)

for ax, eval_result, title in [
    (axes[0], evt_test_eval, 'EvT-OG Test Confusion Matrix'),
    (axes[1], ts_test_eval, 'TimeSformer Test Confusion Matrix'),
]:
    cm_df = eval_result['confusion_matrix']
    cm_display = cm_df.copy()
    cm_display.index = [CLASS_NAME_MAP.get(label, label) for label in cm_display.index]
    cm_display.columns = [CLASS_NAME_MAP.get(label, label) for label in cm_display.columns]
    im = ax.imshow(cm_display.values, cmap='viridis', norm=colors.PowerNorm(gamma=0.5, vmin=0.0, vmax=1.0))
    ax.set_title(title)
    ax.set_xticks(range(len(cm_display.columns)))
    ax.set_yticks(range(len(cm_display.index)))
    ax.set_xticklabels(cm_display.columns, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(cm_display.index, fontsize=8)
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
ts_train_workers = 2

resource_df = pd.DataFrame([
    {
        'Model': 'EvT-OG',
        'Params (M)': evt_test_eval['params_m'],
        'Latency on test (ms)': evt_test_eval['latency_ms'],
        'GPU on test (GB)': evt_test_eval['peak_gpu_mem_gb'],
        'GPU on training (GB)': 8.41,
        'Batch size on training': evt_train_batch_size,
        'Nr workers on training': evt_train_workers,
        'Time to train': '11h 33min',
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
