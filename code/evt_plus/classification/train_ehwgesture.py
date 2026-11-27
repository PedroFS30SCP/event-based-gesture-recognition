import argparse
import copy
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import random
from pathlib import Path
import sys

import numpy as np
import torch

EVT_PLUS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if EVT_PLUS_ROOT not in sys.path:
    sys.path.insert(0, EVT_PLUS_ROOT)

from data_generation import Stream_CLF_DataModule
from trainer import EvNetModel, load_pretrained_backbone, train
import transformations


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REFERENCE_PARAMS = PACKAGE_ROOT / 'configs' / 'evt_plus' / 'DVS128_11CLS' / 'all_params.json'
DEFAULT_FOLDER_NAME = 'ehwgesture_scratch_earlystop_320x240'


def parse_args():
    parser = argparse.ArgumentParser(description='Train the EvT+ EHWGesture classifier.')
    parser.add_argument('--dataset-frames', required=True, help='External EvT+ frame dataset root.')
    parser.add_argument('--reference-params', default=str(DEFAULT_REFERENCE_PARAMS), help='Architecture/training JSON; contains no weights.')
    parser.add_argument('--pretrained-ckpt', default=None, help='External checkpoint required for fine-tuning; omit with --from-scratch.')
    parser.add_argument('--results', required=True, help='External run/output directory, outside this source package.')
    parser.add_argument('--folder-name', default=DEFAULT_FOLDER_NAME)
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Must be divisible by sample_repetitions (2).')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=320)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--precision', type=int, default=32)
    parser.add_argument('--accumulate-grad-batches', type=int, default=1)
    parser.add_argument('--clip-length-ms', type=int, default=1298)
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed used for Python, NumPy, PyTorch, and CUDA.')
    parser.add_argument('--from-scratch', action='store_true',
                        help='Do not load the DVS128 checkpoint; initialize all weights randomly.')
    parser.add_argument('--resume-ckpt', default=None,
                        help='Resume the complete Lightning training state from this checkpoint.')
    parser.add_argument('--checkpoint-every', type=int, default=5,
                        help='Save an additional full checkpoint every N validation epochs.')
    parser.add_argument('--learning-rate', type=float, default=None,
                        help='Override the optimizer learning rate.')
    parser.add_argument('--pct-start', type=float, default=None,
                        help='Override OneCycleLR warm-up fraction.')
    parser.add_argument('--disable-ols', action='store_true',
                        help='Disable online label smoothing for from-scratch training.')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--dry-run-forward', action='store_true')
    args = parser.parse_args()
    if not args.from_scratch and not args.pretrained_ckpt:
        parser.error('--pretrained-ckpt is required unless --from-scratch is set')
    return args


def seed_process(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_reference_params(reference_params_path):
    with open(reference_params_path, 'r') as f:
        return json.load(f)


def build_ehw_params(reference_params, args):
    train_params = copy.deepcopy(reference_params)

    data_params = train_params['data_params']
    data_params.update({
        'dataset_name': 'EHWGesture',
        'path_dataset': args.dataset_frames,
        'height': 240,
        'width': 320,
        'num_classes': 5,
        'val_split': 'val',
        'batch_size': args.batch_size,
        'num_workers': args.workers,
        'pin_memory': False,
        'clip_length_ms': args.clip_length_ms,
        'patch_size': 10,
        'sample_repetitions': 2,
        'h_flip': False,
        'exclude_samples': [],
    })

    model_params = train_params['model_params']
    model_params['pos_encoding']['params']['shape'] = -1
    model_params['downsample_pos_enc'] = -1
    model_params['decoder_params']['opt_classes'] = 5

    training_params = train_params['training_params']
    training_params.update({
        'gpus': args.gpus,
        'max_epochs': args.epochs,
        'precision': args.precision,
        'accumulate_grad_batches': args.accumulate_grad_batches,
    })

    optim_params = train_params['optim_params']
    optim_params['optim_params'].setdefault('weight_decay', 0.01)
    if args.learning_rate is not None:
        optim_params['optim_params']['lr'] = args.learning_rate
    if args.pct_start is not None and optim_params.get('scheduler', {}).get('name') == 'one_cycle_lr':
        optim_params['scheduler']['params']['pct_start'] = args.pct_start
    if args.disable_ols:
        optim_params['use_ols'] = False
    if optim_params.get('scheduler', {}).get('name') == 'one_cycle_lr':
        optim_params['scheduler']['params']['epochs'] = args.epochs

    train_params['callbacks_params'] = [
        ['early_stopping', {
            'monitor': 'val_loss_total',
            'min_delta': 0.0001,
            'patience': args.patience,
            'mode': 'min',
            'verbose': True,
        }],
        ['lr_monitor', {'logging_interval': 'epoch'}],
        ['model_chck', {
            'monitor': 'val_loss_total',
            'mode': 'min',
            'dirpath': '{}/weights/',
            'filename': '{epoch}-{val_loss_total:.5f}-{val_loss_clf:.5f}-{val_acc:.5f}',
            'save_last': True,
            'save_weights_only': False,
            'save_top_k': 1,
            'verbose': True,
        }],
        ['model_chck', {
            'monitor': 'val_acc',
            'mode': 'max',
            'dirpath': '{}/weights/',
            'filename': '{epoch}-{val_loss_total:.5f}-{val_loss_clf:.5f}-{val_acc:.5f}',
            'save_last': False,
            'save_weights_only': False,
            'save_top_k': 1,
            'verbose': True,
        }],
        ['model_chck', {
            'monitor': None,
            'mode': 'min',
            'dirpath': '{}/periodic_weights/',
            'filename': 'epoch-{epoch}',
            'save_last': False,
            'save_weights_only': False,
            'save_top_k': -1,
            'every_n_val_epochs': args.checkpoint_every,
            'verbose': True,
        }],
    ]
    train_params['logger_params'] = {'csv': {'save_dir': '{}', 'name': 'train_log'}}
    return train_params


def dry_run(train_params, pretrained_ckpt, run_forward=False):
    dm = Stream_CLF_DataModule(**train_params['data_params'], data_params=train_params['data_params'])
    train_dl = dm.train_dataloader()
    val_dl = dm.val_dataloader()

    model_params = train_params['model_params']
    model_params['events_dim'] = dm.pixel_dim * train_params['data_params']['patch_size'] * train_params['data_params']['patch_size']
    model_params['decoder_params']['opt_classes'] = dm.num_classes
    model_params['decoder_params']['softmax'] = train_params['optim_params']['loss']['name'] == 'nll'
    if model_params['pos_encoding']['params'].get('shape', -1) == -1:
        model_params['pos_encoding']['params']['shape'] = (dm.height, dm.width)
    if model_params['downsample_pos_enc'] == -1:
        model_params['downsample_pos_enc'] = train_params['data_params']['patch_size']

    model = EvNetModel(model_params, train_params['data_params'], train_params['optim_params'])
    if pretrained_ckpt is not None:
        load_pretrained_backbone(model, pretrained_ckpt, ['pos_encoding', 'decoder.linear_3'])
    else:
        print(' - From scratch: no pretrained checkpoint loaded')

    print('Dry run OK')
    print(f' - train samples: {train_dl.dataset.num_samples}')
    print(f' - val samples: {val_dl.dataset.num_samples}')
    print(f' - num classes: {dm.num_classes}')
    print(f' - padded shape: {(dm.height, dm.width)}')
    print(f' - events_dim: {model_params["events_dim"]}')

    if run_forward:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device).eval()
        batch = next(iter(val_dl))
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        batch['event_frames'] = transformations.window_partition(
            batch['event_frames'],
            train_params['data_params']['patch_size'],
            validation=True,
            min_activations_per_patch=train_params['data_params']['min_activations_per_patch'],
            drop_token=train_params['data_params']['drop_token'],
            chunk_len_ms=train_params['data_params']['chunk_len_ms'],
            maxTime=train_params['data_params']['MT'],
            patch_by_last_k=train_params['data_params']['patch_by_last_k'],
            reduce_tokens=True,
        )
        with torch.no_grad():
            logits = model(batch)
        print(f' - forward device: {device}')
        print(f' - forward logits shape: {tuple(logits.shape)}')


def main():
    args = parse_args()
    seed_process(args.seed)
    reference_params = load_reference_params(args.reference_params)
    train_params = build_ehw_params(reference_params, args)
    pretrained_ckpt = None if args.from_scratch else args.pretrained_ckpt

    if args.dry_run:
        dry_run(train_params, pretrained_ckpt, args.dry_run_forward)
        return

    train(
        args.folder_name,
        args.results,
        **train_params,
        pretrained_ckpt=pretrained_ckpt,
        pretrained_skip_prefixes=['pos_encoding', 'decoder.linear_3'] if pretrained_ckpt else None,
        resume_ckpt=args.resume_ckpt,
        seed=args.seed,
        deterministic=True,
    )


if __name__ == '__main__':
    main()
