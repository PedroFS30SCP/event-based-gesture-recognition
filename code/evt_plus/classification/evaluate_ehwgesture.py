import argparse
import csv
import glob
import json
import os
import pickle
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from tqdm import tqdm


EVT_PLUS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if EVT_PLUS_ROOT not in sys.path:
    sys.path.insert(0, EVT_PLUS_ROOT)

from data_generation import Stream_CLF_DataModule
from EvT_CLF import EvT_CLF
import transformations


CLASS_NAMES = ['FT', 'OC', 'PS', 'NOSE', 'TR']


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate an EvT+ EHWGesture classification run.')
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def checkpoint_score(path):
    name = os.path.basename(path)
    acc_match = re.search(r'val_acc=([0-9]+(?:\.[0-9]+)?)', name)
    loss_match = re.search(r'val_loss_total=([0-9]+(?:\.[0-9]+)?)', name)
    acc = float(acc_match.group(1)) if acc_match else float('-inf')
    loss = float(loss_match.group(1)) if loss_match else float('inf')
    return acc, -loss, os.path.getmtime(path)


def resolve_checkpoint(model_dir, checkpoint):
    if checkpoint is not None:
        return checkpoint
    candidates = glob.glob(os.path.join(model_dir, 'weights', '*.ckpt'))
    if not candidates:
        raise FileNotFoundError(f'No .ckpt files found in {os.path.join(model_dir, "weights")}')
    return sorted(candidates, key=checkpoint_score)[-1]


def load_params(model_dir, split, batch_size, workers):
    with open(os.path.join(model_dir, 'all_params.json'), 'r') as f:
        all_params = json.load(f)
    data_params = all_params['data_params']
    data_params['sample_repetitions'] = 1
    data_params['num_workers'] = workers
    data_params['pin_memory'] = False
    data_params['batch_size'] = batch_size
    data_params['val_split'] = split
    return all_params


def load_model(all_params, checkpoint, device):
    model = EvT_CLF(**all_params['model_params']).eval().to(device)
    checkpoint_obj = torch.load(checkpoint, map_location=device)
    state_dict = checkpoint_obj.get('state_dict', checkpoint_obj)
    if any(key.startswith('backbone.') for key in state_dict):
        state_dict = {
            key[len('backbone.'):]: value
            for key, value in state_dict.items()
            if key.startswith('backbone.')
        }
    model.load_state_dict(state_dict)
    return model


def save_confusion_matrix_png(output_path, cm, class_names):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues', vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel='True label',
        xlabel='Predicted label',
        title='Confusion Matrix - EHWGesture',
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    threshold = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f'{cm[i, j]:.1f}', ha='center', va='center',
                    color='white' if cm[i, j] > threshold else 'black')

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_outputs(output_dir, stats, per_class_rows, cm, predictions):
    os.makedirs(output_dir, exist_ok=True)
    class_names = stats['class_names']
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    cm_labels = [f'{idx}. {name}' for idx, name in enumerate(class_names)]
    cm_df = pd.DataFrame(cm_normalized, index=cm_labels, columns=cm_labels)

    with open(os.path.join(output_dir, 'stats_test.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    with open(os.path.join(output_dir, 'per_class_recall_test_ehwgesture.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['class', 'recall'])
        writer.writeheader()
        for row in per_class_rows:
            writer.writerow({'class': f'{row["class_id"]}. {row["class_name"]}', 'recall': row['recall']})

    pd.DataFrame(cm, index=cm_labels, columns=cm_labels).to_csv(
        os.path.join(output_dir, 'confusion_matrix_counts_test_ehwgesture.csv')
    )
    cm_df.to_csv(os.path.join(output_dir, 'confusion_matrix_normalized_test_ehwgesture.csv'))

    with open(os.path.join(output_dir, 'confusion_matrix_test_ehwgesture.pckl'), 'wb') as f:
        pickle.dump(cm_df, f)

    save_confusion_matrix_png(
        os.path.join(output_dir, 'confusion_matrix_test_ehwgesture.png'),
        cm_normalized,
        cm_labels,
    )

    with open(os.path.join(output_dir, 'predictions_test.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['sample_name', 'class_true', 'class_pred'])
        writer.writeheader()
        writer.writerows(predictions)


def main():
    args = parse_args()
    device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')
    checkpoint = resolve_checkpoint(args.model_dir, args.checkpoint)
    output_dir = args.output_dir or os.path.join(args.model_dir, 'test_log')

    all_params = load_params(args.model_dir, args.split, args.batch_size, args.workers)
    data_params = all_params['data_params']
    model = load_model(all_params, checkpoint, device)

    dm = Stream_CLF_DataModule(**data_params, data_params=data_params)
    dl = dm.val_dataloader()

    y_true, y_pred, sample_names = [], [], []
    with torch.no_grad():
        for batch in tqdm(dl):
            batch_sample_names = batch.pop('sample_names')
            batch = {k: v.to(device) for k, v in batch.items()}
            batch['event_frames'] = transformations.window_partition(
                batch['event_frames'],
                data_params['patch_size'],
                validation=True,
                min_activations_per_patch=data_params['min_activations_per_patch'],
                drop_token=data_params['drop_token'],
                chunk_len_ms=data_params['chunk_len_ms'],
                maxTime=data_params['MT'],
                patch_by_last_k=data_params['patch_by_last_k'],
                reduce_tokens=True,
            )
            logits = model(batch)
            preds = logits.argmax(1)
            y_true.extend(batch['labels'].detach().cpu().numpy().tolist())
            y_pred.extend(preds.detach().cpu().numpy().tolist())
            sample_names.extend(batch_sample_names)

    labels = list(range(data_params['num_classes']))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    per_class_rows = []
    for class_id in labels:
        per_class_rows.append({
            'class_id': class_id,
            'class_name': CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id),
            'support': int(cm[class_id].sum()),
            'recall': float(recalls[class_id]),
        })

    predictions = [
        {
            'sample_name': sample_name,
            'class_true': CLASS_NAMES[int(t)],
            'class_pred': CLASS_NAMES[int(p)],
        }
        for sample_name, t, p in zip(sample_names, y_true, y_pred)
    ]

    stats = {
        'split': args.split,
        'checkpoint': checkpoint,
        'num_samples': len(y_true),
        'top1_acc': float(acc),
        'top1_acc_percent': float(acc * 100.0),
        'num_correct': int(np.trace(cm)),
        'num_incorrect': int(len(y_true) - np.trace(cm)),
        'macro_recall': float(np.mean(recalls)),
        'macro_recall_percent': float(np.mean(recalls) * 100.0),
        'class_names': CLASS_NAMES[:data_params['num_classes']],
    }
    save_outputs(output_dir, stats, per_class_rows, cm, predictions)

    print(f'Checkpoint: {checkpoint}')
    print(f'Output dir: {output_dir}')
    print(f'Top-1 accuracy: {acc * 100.0:.2f}%')


if __name__ == '__main__':
    main()
