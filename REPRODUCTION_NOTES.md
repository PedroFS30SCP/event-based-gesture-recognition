# Reproduction Guide

This guide gives the external directory layout and command order for the benchmark workflows. Run commands from the `proposed_benchmark` directory. Keep source code here; place raw datasets, annotations, pretrained checkpoints, generated frames, model checkpoints, logs, and evaluation files under separate external roots.

## 1. External directory layout

Set paths to locations on the machine that will run the benchmark. The example `/data` roots are illustrative.

```bash
export BENCHMARK_DATA_ROOT=/data/benchmark_data
export BENCHMARK_RUNS_ROOT=/data/benchmark_runs
export BENCHMARK_OUTPUT_ROOT=/data/benchmark_outputs
export EHW_RAW_ROOT=$BENCHMARK_DATA_ROOT/EHWGesture
export EHW_DATAEVENT_ROOT=$EHW_RAW_ROOT/DataEvent
export EHW_TRIGGER_ROOT=$EHW_RAW_ROOT/Annotations/GestureTriggers
export EHW_SPLIT_ROOT=$BENCHMARK_DATA_ROOT/protocol/EHWGesture
export EVTOG_EHW_ROOT=$BENCHMARK_DATA_ROOT/evt_og/EHWGesture
export EVTOG_DVS128_ROOT=$BENCHMARK_DATA_ROOT/evt_og/DVS128
export EVTP_DVS128_ROOT=$BENCHMARK_DATA_ROOT/evt_plus/DVS128
export DVS128_RAW_ROOT=$BENCHMARK_DATA_ROOT/DVS128
export E2VID_CHECKPOINT=/data/models/E2VID_lightweight.pth.tar
export TIMESFORMER_SSV2_CHECKPOINT=/data/models/TimeSformer_divST_8_224_SSv2.pyth
export EVTOG_DVS128_RUN=/data/models/DVS128_11_24ms_dwn
export EVTOG_DVS128_10CLS_RUN=/data/models/DVS128_10CLS
export EVTP_DVS128_RUN=/data/models/EvTPlus_DVS128_11CLS
export EVTP_DVS128_CHECKPOINT=/data/models/EvTPlus_DVS128_11CLS/weights/model_weights.ckpt
export EVTP_DVS128_10CLS_CHECKPOINT=/data/models/EvTPlus_DVS128_10CLS/weights/model_weights.ckpt
```

The EHWGesture root should contain `DataEvent/`, `DataKinects/`, and `Annotations/GestureTriggers/`. The split-list generator below creates external EHWGesture recording lists from the packaged subject protocol. The DVS128 root should contain the AEDAT recordings and label CSVs; its exact recording split lists are packaged under `configs/dvs128_recording_split/`. External EvT-OG and EvT+ frame roots use `train/`, `val/`, and `test/` subdirectories.

The scripts use their command-line path options or the environment variables above. Set `BENCHMARK_OUTPUT_ROOT` for Event Bridge and appendix outputs. Set `BENCHMARK_EXTERNAL_ROOT` to an external staging tree containing the Event Bridge source inputs referenced by those scripts. Optional Event Bridge inputs use `EHW_KINECT_ARCHIVE`, `EHW_AEDAT_SOURCE`, and `EVENT_BRIDGE_MASTER_RGB_MANIFEST`.

## 2. Environments

Create and activate the environment for the workflow being run:

```bash
conda env create -f environments/benchmark_py37_cuda117.yml
conda env create -f environments/evt_og_py37_cuda113.yml
conda env create -f code/timesformer/environment.yml
conda env create -f code/v2e/environment.yml
```

Run Event Bridge v2e and E2VID steps in environments that satisfy both projects' requirements. The included environment files retain the legacy Python/PyTorch/CUDA versions used by the corresponding code families.

## 3. EvT+ on EHWGesture, trained from random initialization

The one-command workflow segments every recorded EHWGesture speed condition, builds EvT+ event frames, and trains the five-class model with no pretrained weights:

```bash
export EHW_DATAEVENT_ROOT=$EHW_RAW_ROOT/DataEvent
export BENCHMARK_ARTIFACT_ROOT=$BENCHMARK_RUNS_ROOT/evtplus_artifacts
bash scripts/reproduce_evtplus_scratch.sh
```

The launcher uses these settings from `configs/evtplus_scratch_6s.yaml`: six-second clips; 320×240; 24 ms chunks; K=3; MT=256,000; 1,298 ms clip length; patch size 10; AdamW at 0.0003; OneCycleLR with `pct_start=0.1`; batch size 16; 320 maximum epochs; 30-epoch validation-loss patience; seed 0; deterministic training. FT, OC, and PS include slow, normal, and fast recordings where present; NOSE and TR use their unpaced recordings.

The script writes source-derived clips and frame folders, run metadata, model checkpoints, and training logs beneath the external artifact root. It checks for the dissertation's 2,112/507/660 split counts before exiting successfully. The dissertation's adjusted run selected epoch 61 and stopped before the 320-epoch maximum after an internal CUDA assertion; the launcher supports resuming from a full Lightning checkpoint. For test evaluation, select the timestamped model directory containing `all_params.json`:

```bash
RUN_PARENT="$BENCHMARK_ARTIFACT_ROOT/evtplus_scratch_6s_seed0/training/evtplus_scratch_6s_seed0"
RUN_DIR="$(find "$RUN_PARENT" -name all_params.json -printf '%h\n' | sort | tail -n 1)"
python code/evt_plus/classification/evaluate_ehwgesture.py \
  --model-dir "$RUN_DIR" \
  --output-dir "$BENCHMARK_ARTIFACT_ROOT/evtplus_scratch_6s_seed0/evaluation" \
  --split test --device cuda
```

For a one-batch setup check before a full run, add `--dry-run`; add `--dry-run-forward` to execute a forward pass on a sample batch.

### Transfer-learning EvT+ variants

The dissertation also fine-tunes EvT+ on normal-speed EHWGesture clips using the DVS128 10-class and 11-class initializations. Generate 5–8 second clips locally from the external recordings, then convert them to the EvT+ FIFO format:

```bash
export EVTP_EHW_ROOT="$BENCHMARK_DATA_ROOT/evt_plus/EHWGesture"
python code/ehwgesture/build_ehwgesture_5_8s.py \
  --ehw-root "$EHW_RAW_ROOT" --split-root "$EHW_SPLIT_ROOT" \
  --output-root "$EVTP_EHW_ROOT/5_8s_normal/raw"
python code/evt_plus/dataset_scripts/ehwgesture_to_frames.py \
  --raw-root "$EVTP_EHW_ROOT/5_8s_normal/raw" \
  --output-root "$EVTP_EHW_ROOT/5_8s_normal/frames" \
  --width 320 --height 240
```

For fixed six-second normal-speed clips, use the same three temporal windows as the benchmark and select only the normal-speed recordings:

```bash
python code/ehwgesture/build_ehwgesture_6s.py \
  --dataevent-root "$EHW_DATAEVENT_ROOT" \
  --aedat-output-root "$EVTP_EHW_ROOT/6s_normal/raw" \
  --pckl-output-root "$EVTP_EHW_ROOT/6s_normal/evtog_samples" \
  --speed-conditions normal
python code/evt_plus/dataset_scripts/ehwgesture_to_frames.py \
  --raw-root "$EVTP_EHW_ROOT/6s_normal/raw" \
  --output-root "$EVTP_EHW_ROOT/6s_normal/frames" \
  --width 320 --height 240
```

Fine-tune each dataset variant with the matching external EvT+ DVS128 checkpoint. Use `--epochs 80 --patience 10` and repeat the command for both the 10-class and 11-class initialization files:

```bash
python code/evt_plus/classification/train_ehwgesture.py \
  --dataset-frames "$EVTP_EHW_ROOT/5_8s_normal/frames" \
  --pretrained-ckpt "$EVTP_DVS128_CHECKPOINT" \
  --results "$BENCHMARK_RUNS_ROOT/evt_plus" \
  --folder-name ehwgesture_5_8s_normal \
  --epochs 80 --patience 10 --batch-size 16 --workers 0 --gpus 1
```

Change the frame root and run name to `6s_normal` for the fixed-segment variant. The selected checkpoint is the maximum `val_acc` checkpoint; evaluate it with `code/evt_plus/classification/evaluate_ehwgesture.py` using the external timestamped run directory and `--split test`.

## 4. EHWGesture EvT-OG event workflow

Create the shared external recording lists from the packaged subject split before preparing event or RGB inputs:

```bash
python code/ehwgesture/build_ehwgesture_split_lists.py \
  --ehw-root "$EHW_RAW_ROOT" \
  --output-dir "$EHW_SPLIT_ROOT"
```

The generator scans `DataEvent/`, assigns each recording by the subject lists in `configs/ehwgesture_subject_split.yaml`, and writes `trials_to_train.txt`, `trials_to_val.txt`, and `trials_to_test.txt` under the external split root.

### 4.1 Build the full-recording event samples at native resolution

The full-recording EvT-OG experiments use all 1,100 EHWGesture recordings across the available speed conditions. The package split lists assign complete recordings by subject. Build raw event samples once, then create the native 320×240 12 ms event-frame tensors:

```bash
python code/evt_og/dataset_scripts/ehw/ehwgesture_split_dataset.py \
  --raw-root "$EHW_RAW_ROOT" --split-root "$EHW_SPLIT_ROOT" \
  --output-root "$EVTOG_EHW_ROOT/clean_dataset" --splits all

python code/evt_og/dataset_scripts/ehw/ehwgesture.py \
  --ehw-root "$EVTOG_EHW_ROOT" \
  --input-name clean_dataset \
  --output-name clean_dataset_frames_12000_320x240 \
  --width 320 --height 240 --mode all
```

The event tensors use 12 ms chunks and preserve event polarity and counts. The 320×240 root is the source for the original-resolution, hard-downsampled, cropped, and trigger-centred variants.

### 4.2 Full-recording spatial variants and EvT-OG training

The hard-downsampled representation uses integer floor scaling from 320×240 to 128×128 and accumulates events that land on the same output pixel:

```bash
python code/evt_og/dataset_scripts/ehw/ehwgesture.py \
  --ehw-root "$EVTOG_EHW_ROOT" \
  --input-name clean_dataset \
  --output-name spatial/hard128/frames_12000 \
  --width 128 --height 128 --mode all
```

Build the adaptive EvDownsampling variant from the same split manifests. These explicit settings record the method parameters, then the utility bins the resulting stream into 12 ms EvT frames:

```bash
for split in train val test; do
  python code/evt_og/dataset_scripts/ehw/ehwgesture_evdownsampling.py \
    --dataevent-root "$EHW_DATAEVENT_ROOT" \
    --split-root "$EHW_SPLIT_ROOT" --split "$split" \
    --output-root "$EVTOG_EHW_ROOT/spatial/evdownsampling" \
    --raw-width 320 --raw-height 240 --width 128 --height 128 \
    --evdown-dt-ms 1 --tau-theta-ms 420 --tau-accumulator-ms 16 --beta 1.2 \
    --chunk-len-ms 12 --min-events-per-chunk 5
done
```

Build the 150×150 author-style fixed event crop from the native-resolution raw event samples. The same x=100:250 and y=50:200 region is used throughout each recording:

```bash
python code/evt_og/dataset_scripts/ehw/ehwgesture_crop.py \
  --input-root "$EVTOG_EHW_ROOT/clean_dataset" \
  --output-root "$EVTOG_EHW_ROOT/spatial/crop150" \
  --mode all --crop 100,50,250,200 --width 150 --height 150 \
  --chunk-len-ms 12 --min-events-per-chunk 5
```

Fine-tune the four full-recording configurations from the external 11-class EvT-OG DVS128 model. This loop builds the 320×240 baseline, hard-downsampled 128×128, EvDownsampling 128×128, and cropped 150×150 runs, then evaluates each selected `val_acc` checkpoint on its test split:

```bash
while IFS='|' read -r name data_dir width height; do
  python code/evt_og/train_ehwgesture.py \
    --pretrained-model-dir "$EVTOG_DVS128_RUN" \
    --data-folder "$data_dir" \
    --results "$BENCHMARK_RUNS_ROOT/evt_og" --output-name "$name" \
    --batch-size 16 --workers 0 --val-workers 0 --max-epochs 80 --gpus 1 \
    --event-width "$width" --event-height "$height"

  python code/evt_og/evaluation_stats_ehwgesture.py \
    --path-model "$BENCHMARK_RUNS_ROOT/evt_og/$name" \
    --data-folder "$data_dir" --event-width "$width" --event-height "$height" \
    --output-dir "$BENCHMARK_OUTPUT_ROOT/evt_og/$name/test" \
    --skip-flops --save-artifacts
done <<EOF
full_320x240|$EVTOG_EHW_ROOT/clean_dataset_frames_12000_320x240|320|240
hard_downsampling_128|$EVTOG_EHW_ROOT/spatial/hard128/frames_12000|128|128
evdownsampling_128|$EVTOG_EHW_ROOT/spatial/evdownsampling/128x128/clean_dataset_frames_12000|128|128
crop_150x150|$EVTOG_EHW_ROOT/spatial/crop150|150|150
EOF
```

The dissertation's full-recording spatial comparison uses the 11-class initialization for all four variants. The EvDownsampling utility writes separate `train/`, `val/`, and `test/` folders and stops with an error if a recording listed by the split manifests is absent.

### 4.3 Normal-speed temporal variants

The variable 5–8 second and fixed six-second EvT-OG experiments use only normal-speed recordings, preserving the same three temporal windows and subject split:

```bash
python code/ehwgesture/build_ehwgesture_5_8s.py \
  --ehw-root "$EHW_RAW_ROOT" --split-root "$EHW_SPLIT_ROOT" \
  --output-root "$EVTOG_EHW_ROOT/5_8s_normal/raw"
python code/evt_og/dataset_scripts/ehw/ehwgesture_split_dataset_5s.py \
  --raw-root "$EVTOG_EHW_ROOT/5_8s_normal/raw" \
  --output-root "$EVTOG_EHW_ROOT/5_8s_normal/clean_dataset" --splits all
python code/evt_og/dataset_scripts/ehw/ehwgesture.py \
  --ehw-root "$EVTOG_EHW_ROOT" \
  --input-name 5_8s_normal/clean_dataset \
  --output-name 5_8s_normal/frames_12000_320x240 \
  --width 320 --height 240 --mode all

python code/ehwgesture/build_ehwgesture_6s.py \
  --dataevent-root "$EHW_DATAEVENT_ROOT" \
  --aedat-output-root "$EVTOG_EHW_ROOT/fixed6_normal/raw" \
  --pckl-output-root "$EVTOG_EHW_ROOT/fixed6_normal/clean_dataset" \
  --speed-conditions normal
python code/evt_og/dataset_scripts/ehw/ehwgesture.py \
  --ehw-root "$EVTOG_EHW_ROOT" \
  --input-name fixed6_normal/clean_dataset \
  --output-name fixed6_normal/frames_12000_320x240 \
  --width 320 --height 240 --mode all
```

Fine-tune each temporal variant from the matching external 10-class or 11-class DVS128 EvT-OG model directory. The example below shows the 11-class initialization; repeat with the 10-class directory and distinct run names for the other reported results:

```bash
python code/evt_og/train_ehwgesture.py \
  --pretrained-model-dir "$EVTOG_DVS128_RUN" \
  --data-folder "$EVTOG_EHW_ROOT/5_8s_normal/frames_12000_320x240" \
  --results "$BENCHMARK_RUNS_ROOT/evt_og" \
  --output-name ehwgesture_5_8s_normal_11cls \
  --batch-size 16 --workers 0 --val-workers 0 \
  --max-epochs 80 --gpus 1 --event-width 320 --event-height 240
```

Change the data folder and run name to `fixed6_normal/frames_12000_320x240` and `ehwgesture_fixed6_normal_11cls` for the fixed-segment experiment. Evaluate both runs with `evaluation_stats_ehwgesture.py`, pointing `--path-model` to the run-name folder, `--data-folder` to the corresponding frame folder, and `--output-dir` to a separate external test-artifact directory.

### 4.4 Trigger-centred EvT-OG evaluation

Trigger annotations are available for test recordings only. Train the 320×240 model with the regular full-recording training split, then centre each test window on the annotated trigger nearest the temporal centre. Tremor samples remain centred near the recording midpoint:

```bash
python code/evt_og/train_ehwgesture.py \
  --pretrained-model-dir "$EVTOG_DVS128_RUN" \
  --data-folder "$EVTOG_EHW_ROOT/clean_dataset_frames_12000_320x240" \
  --results "$BENCHMARK_RUNS_ROOT/evt_og" \
  --output-name ehwgesture_trigger_320x240 \
  --batch-size 16 --workers 0 --val-workers 0 \
  --max-epochs 80 --gpus 1 --event-width 320 --event-height 240

python code/evt_og/evaluation_stats_ehwgesture_trigger.py \
  --path-model "$BENCHMARK_RUNS_ROOT/evt_og/ehwgesture_trigger_320x240" \
  --data-folder "$EVTOG_EHW_ROOT/clean_dataset_frames_12000_320x240" \
  --trigger-root "$EHW_TRIGGER_ROOT" \
  --temporal-crop-mode trigger_center \
  --artifacts-dir "$BENCHMARK_OUTPUT_ROOT/evt_og/trigger_center_test" \
  --skip-flops --save-artifacts
```

The test-only trigger evaluation contains 199 samples. Trigger labels are FT=tapping; OC=open/closed; PS=palm/forehand; NOSE=inward/outward. TR has no trigger label, as recorded in `configs/ehwgesture_trigger_labels.yaml`.

## 5. DVS128 event-model workflows

### 5.1 EvT-OG

Prepare the split-organized event samples and event-frame tensors. The packaged recording manifests preserve the DVS128 recording-level split:

```bash
python code/evt_og/dataset_scripts/dvs128/dvs128_split_dataset.py \
  --raw-root "$DVS128_RAW_ROOT" \
  --train-list configs/dvs128_recording_split/trials_to_train.txt \
  --val-list configs/dvs128_recording_split/trials_to_val.txt \
  --test-list configs/dvs128_recording_split/trials_to_test.txt \
  --output-root "$EVTOG_DVS128_ROOT/clean_dataset"

python code/evt_og/dataset_scripts/dvs128/dvs128.py \
  --input-root "$EVTOG_DVS128_ROOT/clean_dataset" \
  --output-root "$EVTOG_DVS128_ROOT/clean_dataset_frames_12000" \
  --mode all
```

The dissertation evaluates the authors' pretrained 11-class EvT-OG checkpoint on this test split. Point `EVTOG_DVS128_RUN` at the external author model directory containing `all_params.json` and `weights/`, then run:

```bash
export BENCHMARK_DEVICE=cuda:0
python code/evt_og/evaluation_stats.py
```

The included `code/evt_og/train.py` entry point can train an additional DVS128 model from the packaged 11-class recipe; its run and checkpoint are written under the external `--results` path.

### 5.2 EvT+

Convert IBM DVS Gesture recordings to the EvT+ FIFO format using the same packaged recording split:

```bash
python code/evt_plus/dataset_scripts/dvs128_to_frames.py \
  --raw-root "$DVS128_RAW_ROOT" \
  --train-list configs/dvs128_recording_split/trials_to_train.txt \
  --val-list configs/dvs128_recording_split/trials_to_val.txt \
  --test-list configs/dvs128_recording_split/trials_to_test.txt \
  --output-root "$EVTP_DVS128_ROOT/dataset_frames"
```

To evaluate the authors' pretrained EvT+ DVS128 checkpoint, point `EVTP_DVS128_RUN` at the external model directory containing its architecture JSON and checkpoint, then run:

```bash
python code/evt_plus/classification/evaluate_clf_model.py \
  --model-dir "$EVTP_DVS128_RUN" \
  --dataset-frames "$EVTP_DVS128_ROOT/dataset_frames" \
  --split test --device cuda --mode performance
```

`code/evt_plus/classification/train_dvs128.py` provides an optional training entry point that writes a new external run; fine-tuning experiments can then use the resulting checkpoint with `train_ehwgesture.py`.

### 5.3 TimeSformer

The DVS128 frame workflow uses E2VID-reconstructed PNG frames and timestamp files. Use the packaged recording-level lists under `configs/dvs128_recording_split/` to reconstruct frames outside the package. The same lists are the defaults for the EvT-OG and EvT+ DVS128 converters:

```bash
export DVS128_TIMESFORMER_ROOT="$BENCHMARK_DATA_ROOT/timesformer/DVS128"
bash scripts/reconstruct_dvs128_frames.sh
```

Build the clip manifests using those three list files:

```bash
python code/timesformer/tools/prepare_dvs128_manifest.py \
  --dvs-root "$DVS128_TIMESFORMER_ROOT" \
  --output-dir "$DVS128_TIMESFORMER_ROOT/manifests" \
  --train-list configs/dvs128_recording_split/trials_to_train.txt \
  --val-list configs/dvs128_recording_split/trials_to_val.txt \
  --test-list configs/dvs128_recording_split/trials_to_test.txt \
  --clip-len 8 --stride 4 --path-mode rel
```

Fine-tune and evaluate with `configs/timesformer/DVS128/TimeSformer_divST_8x1_128_finetune.yaml`, setting `DATA.PATH_TO_DATA_DIR` to the manifest directory, `DATA.PATH_PREFIX` to the E2VID frame root, and `OUTPUT_DIR` to an external run directory. Use `tools/train_net.py` for training and `tools/test_net.py` for evaluation.

## 6. EHWGesture TimeSformer event-to-frame workflow

Generate the EHWGesture train/validation/test recording lists as described in Section 4. Reconstruct each 320×240 event recording with E2VID at 30 FPS, resize the grayscale frames to the target model resolution, and build eight-frame clips with stride four. Full recordings are used by default; the manifest builder only restricts to trigger-active intervals when `--active-trigger-interval` is explicitly supplied.

```bash
export EHW_TS_ROOT="$BENCHMARK_DATA_ROOT/timesformer/EHWGesture"
python code/timesformer/tools/reconstruct_ehwgesture_e2vid.py \
  --ehw-root "$EHW_RAW_ROOT" --split-root "$EHW_SPLIT_ROOT" \
  --output-root "$EHW_TS_ROOT/e2vid_frames_224" \
  --checkpoint "$E2VID_CHECKPOINT" --width 224 --height 224
python code/timesformer/tools/prepare_ehwgesture_manifest.py \
  --raw-root "$EHW_RAW_ROOT" --split-root "$EHW_SPLIT_ROOT" \
  --frames-root "$EHW_TS_ROOT/e2vid_frames_224" \
  --output-dir "$EHW_TS_ROOT/manifests/e2vid_224_8f_stride4" \
  --clip-len 8 --stride 4 --path-mode rel --frame-ext png --strict
```

Train and evaluate the 224×224 event-frame configuration:

```bash
python code/timesformer/tools/run_net_ehwgesture.py \
  --cfg configs/timesformer/EHWGesture/TimeSformer_divST_8x1_224_finetune.yaml \
  TRAIN.CHECKPOINT_FILE_PATH "$TIMESFORMER_SSV2_CHECKPOINT" \
  DATA.PATH_TO_DATA_DIR "$EHW_TS_ROOT/manifests/e2vid_224_8f_stride4" \
  DATA.PATH_PREFIX "$EHW_TS_ROOT/e2vid_frames_224" \
  TRAIN.BATCH_SIZE 4 TEST.BATCH_SIZE 4 \
  DATA_LOADER.NUM_WORKERS 2 NUM_GPUS 1 \
  OUTPUT_DIR "$BENCHMARK_RUNS_ROOT/timesformer/ehwgesture_e2vid_224"

python code/timesformer/tools/test_net.py \
  --cfg configs/timesformer/EHWGesture/TimeSformer_divST_8x1_224_finetune.yaml \
  TRAIN.ENABLE False TEST.ENABLE True \
  TEST.CHECKPOINT_FILE_PATH "$BENCHMARK_RUNS_ROOT/timesformer/ehwgesture_e2vid_224/checkpoints/checkpoint_best.pyth" \
  DATA.PATH_TO_DATA_DIR "$EHW_TS_ROOT/manifests/e2vid_224_8f_stride4" \
  DATA.PATH_PREFIX "$EHW_TS_ROOT/e2vid_frames_224" \
  TEST.BATCH_SIZE 4 DATA_LOADER.NUM_WORKERS 2 NUM_GPUS 1 \
  OUTPUT_DIR "$BENCHMARK_RUNS_ROOT/timesformer/ehwgesture_e2vid_224"
```

Repeat the reconstruction and manifest commands with `e2vid_frames_128`, `--width 128 --height 128`, and manifest folder `e2vid_128_8f_stride4`. Use `configs/timesformer/EHWGesture/TimeSformer_divST_8x1_128_finetune.yaml` and external run directory `timesformer/ehwgesture_e2vid_128` for training and evaluation. The selected model checkpoint is `checkpoints/checkpoint_best.pyth`.

## 7. EHWGesture TimeSformer RGB workflow

Extract the author-style master-camera crop at 224×224 and build eight-frame clips with stride four:

```bash
python code/timesformer/tools/prepare_ehwgesture_crop_frames.py \
  --raw-root "$EHW_RAW_ROOT" --split-root "$EHW_SPLIT_ROOT" \
  --output-root "$EHW_TS_ROOT/crop_frames_224" \
  --camera master --splits all --width 224 --height 224 --image-ext png

python code/timesformer/tools/prepare_ehwgesture_manifest.py \
  --raw-root "$EHW_RAW_ROOT" --split-root "$EHW_SPLIT_ROOT" \
  --frames-root "$EHW_TS_ROOT/crop_frames_224" \
  --output-dir "$EHW_TS_ROOT/manifests/rgb_224_8f_stride4" \
  --clip-len 8 --stride 4 --path-mode rel --frame-ext png --strict
```

Fine-tune and evaluate from the external SSv2 checkpoint using the same commands as the 224×224 event-frame configuration, replacing `e2vid_frames_224` with `crop_frames_224`, `e2vid_224_8f_stride4` with `rgb_224_8f_stride4`, and the run directory with `timesformer/ehwgesture_rgb_224`.

## 8. Event Bridge workflows

Pipeline A compares original events, E2VID reconstructions, and v2e-regenerated events. Pipeline B converts EHWGesture RGB video to synthetic events and reconstructs frames. The ordered entry points are:

1. Pipeline A: `build_dvs128_manifest.py` or `build_ehwgesture_x01_trial1_manifest.py`; matching `extract_*_inputs.py`; `run_e2vid_*_pipeline_a.py`; `run_v2e_*_pipeline_a.py`; then the matching `pipeline_a_*_visualization.py`.
2. Pipeline B: `build_ehwgesture_x01_trial1_master_rgb_manifest.py`; `extract_ehwgesture_pipeline_b_inputs.py`; `extract_ehwgesture_pipeline_b_frames.py`; `run_v2e_ehwgesture_pipeline_b.py`; `run_e2vid_ehwgesture_pipeline_b.py`; then `pipeline_b_ehwgesture_visualization.py`.
3. Appendix checks and figures: use the scripts in `code/event_bridge/appendix/` after their named Pipeline A/B inputs exist. The `build_figure.py` scripts generate the dissertation figures and provenance records under the external output root.

Set `E2VID_CHECKPOINT` before invoking E2VID steps. Set `BENCHMARK_OUTPUT_ROOT` and `BENCHMARK_EXTERNAL_ROOT` to external folders. Pipeline A/B scripts expose path and sample options through `--help`; all generated files stay under the configured external roots. The notebooks in `code/event_bridge/notebooks/` are source-only viewers for generated outputs and contain no saved cell output.

## 9. External model references

- E2VID lightweight: [RPG E2VID checkpoint](http://rpg.ifi.uzh.ch/data/E2VID/models/E2VID_lightweight.pth.tar).
- TimeSformer SSv2: [official TimeSformer checkpoint](https://www.dropbox.com/s/tybhuml57y24wpm/TimeSformer_divST_8_224_SSv2.pyth?dl=0).
- EvT-OG DVS128 10-class initialization: [EvT-OG author checkpoint](https://drive.google.com/file/d/184I-hOOyGwzsT9uPBUXrbhR2Trou0JJh/view?usp=sharing).
- EvT-OG DVS128 11-class initialization: [EvT-OG author checkpoint](https://drive.google.com/file/d/1pzvVgIC9aSpCjvl3IUQj_NT6JK-fJVHJ/view?usp=sharing).
- EvT+ DVS128 classification models and checkpoint files: [official EventTransformerPlus repository](https://github.com/AlbertoSabater/EventTransformerPlus), under `trained_models/clf_models/`.
- IBM DVS Gesture data: [IBM dataset page](https://research.ibm.com/interactive/dvsgesture/).
- EHWGesture inputs and annotations: use the dataset release and distribution conditions supplied by the authors.

EvT+ training from scratch uses no pretrained model. Fine-tuning workflows receive their initialization through an explicit checkpoint argument or external run directory.
