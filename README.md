# Reproducible Event-Vision Benchmark

This directory contains the source code, configuration, environment files, split metadata, and run instructions for the benchmark workflows in the final dissertation. All generated artifacts are directed to user-selected paths outside this directory.

The package contains no datasets, raw annotation files, pretrained weights, trained checkpoints, training logs, metric outputs, figures, or generated frame/event files. Third-party source retains its accompanying license files. Dataset and checkpoint distribution terms remain with their respective authors.

## Workflow map

| Workflow | Preparation | Training and evaluation |
|---|---|---|
| EHWGesture EvT+ trained from scratch | `code/ehwgesture/build_ehwgesture_split_lists.py`, `code/ehwgesture/build_ehwgesture_6s.py`, then `code/evt_plus/dataset_scripts/ehwgesture_to_frames.py` | `scripts/reproduce_evtplus_scratch.sh`, then `code/evt_plus/classification/evaluate_ehwgesture.py` |
| EHWGesture EvT-OG | Full-resolution 320×240, hard downsampling 128×128, adaptive EvDownsampling 128×128, crop 150×150, and normal-speed 5–8 s / fixed 6 s preparation in `code/evt_og/dataset_scripts/ehw/` and `code/ehwgesture/` | `code/evt_og/train_ehwgesture.py`, `evaluation_stats_ehwgesture.py`, and test-only `evaluation_stats_ehwgesture_trigger.py` |
| DVS128 EvT-OG | Dataset preprocessing in `code/evt_og/dataset_scripts/dvs128/` | `code/evt_og/train.py` and `code/evt_og/evaluation_stats.py` |
| DVS128 EvT+ | `code/evt_plus/dataset_scripts/dvs128_to_frames.py` | `code/evt_plus/classification/train_dvs128.py` and `evaluate_clf_model.py` |
| EHWGesture TimeSformer | RGB crop extraction or E2VID reconstruction via `code/timesformer/tools/reconstruct_ehwgesture_e2vid.py`, then clip manifests | `code/timesformer/tools/run_net_ehwgesture.py` and `test_net.py` |
| DVS128 TimeSformer | E2VID frame generation, then `code/timesformer/tools/prepare_dvs128_manifest.py` | `code/timesformer/tools/train_net.py` and `test_net.py` |
| Event Bridge pipelines | `code/event_bridge/pipeline_A/scripts/` and `pipeline_B/scripts/` | Appendices, verification scripts, and source-only notebooks under `code/event_bridge/` |

## Benchmark protocol references

- `configs/ehwgesture_subject_split.yaml` records the final EHWGesture subject split and the EvT+ sample totals: 2,112 train, 507 validation, and 660 test samples.
- `configs/dvs128_user_split.yaml` records the DVS128 user-level split summary; `configs/dvs128_recording_split/` contains 78 train, 20 validation, and 25 test recording assignments used by each DVS128 workflow.
- `configs/ehwgesture_trigger_labels.yaml` records the trigger vocabulary: FT uses tapping; OC uses open and closed; PS uses palm and forehand; NOSE uses inward and outward; TR has no trigger annotation. Trigger-centred evaluation is limited to test samples.
- `configs/evtplus_scratch_6s.yaml` records the EvT+ scratch-training recipe: six-second, 320×240 input; all recorded speed conditions for FT, OC, and PS; no speed condition for NOSE and TR; fixed seed 0; 320-epoch maximum with validation-loss early stopping.
- TimeSformer uses eight-frame clips and stride four for EHWGesture RGB and E2VID frame workflows; event reconstructions are evaluated at 128×128 and 224×224. The model-specific training and evaluation settings are in `configs/timesformer/`.

## External inputs

Keep raw datasets, annotations, pretrained models, run outputs, and evaluation outputs outside this source directory. Common inputs are:

- EHWGesture DataEvent recordings, DataKinects RGB videos, and GestureTriggers CSV files, acquired under the EHWGesture authors' distribution terms. Recording lists are generated from the packaged subject split.
- IBM DVS Gesture recordings and label CSV files: [IBM DVS Gesture dataset](https://research.ibm.com/interactive/dvsgesture/).
- E2VID lightweight checkpoint: [RPG E2VID model](http://rpg.ifi.uzh.ch/data/E2VID/models/E2VID_lightweight.pth.tar).
- TimeSformer SSv2 checkpoint: [TimeSformer SSv2 model](https://www.dropbox.com/s/tybhuml57y24wpm/TimeSformer_divST_8_224_SSv2.pyth?dl=0).
- EvT-OG DVS128 10-class initialization: [author checkpoint](https://drive.google.com/file/d/184I-hOOyGwzsT9uPBUXrbhR2Trou0JJh/view?usp=sharing).
- EvT-OG DVS128 11-class initialization: [author checkpoint](https://drive.google.com/file/d/1pzvVgIC9aSpCjvl3IUQj_NT6JK-fJVHJ/view?usp=sharing).
- EvT+ DVS128 classification model files: [official EventTransformerPlus repository](https://github.com/AlbertoSabater/EventTransformerPlus), under `trained_models/clf_models/`. The EvT+ scratch workflow does not load an initialization checkpoint.

## Environments

Create the environment matching each codebase rather than combining the legacy framework versions:

- `environments/benchmark_py37_cuda117.yml`: EvT+, E2VID, and shared event-processing environment snapshot.
- `environments/evt_og_py37_cuda113.yml`: EvT-OG environment snapshot.
- `code/timesformer/environment.yml`: TimeSformer environment.
- `code/v2e/environment.yml`: v2e environment.

Each environment targets legacy Python and CUDA packages. Match the installed NVIDIA driver to the selected CUDA runtime and retain the environment file used for each run alongside the external run metadata.

## Quick start: EvT+ EHWGesture from scratch

Run commands from the `proposed_benchmark` directory. Set the external data and artifact roots, then run the end-to-end preparation and training launcher:

```bash
export EHW_DATAEVENT_ROOT=/external/EHWGesture/DataEvent
export BENCHMARK_ARTIFACT_ROOT=/external/benchmark_artifacts
bash scripts/reproduce_evtplus_scratch.sh
```

The launcher creates six-second clips, EvT+ event frames, checkpoints, parameter metadata, and training logs under `BENCHMARK_ARTIFACT_ROOT/evtplus_scratch_6s_seed0/`. No input, generated sample, checkpoint, or log is written into this package. The script checks the expected split totals before returning successfully.

Use the timestamped training folder for test evaluation and direct the evaluation files to an external directory:

```bash
RUN_PARENT="$BENCHMARK_ARTIFACT_ROOT/evtplus_scratch_6s_seed0/training/evtplus_scratch_6s_seed0"
RUN_DIR="$(find "$RUN_PARENT" -name all_params.json -printf '%h\n' | sort | tail -n 1)"
python code/evt_plus/classification/evaluate_ehwgesture.py \
  --model-dir "$RUN_DIR" \
  --output-dir "$BENCHMARK_ARTIFACT_ROOT/evtplus_scratch_6s_seed0/evaluation" \
  --split test --device cuda
```

## Full execution guide

See [REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md) for external directory layout, all spatial and temporal EvT-OG variants, trigger evaluation, TimeSformer, Event Bridge, and checkpoint references. `SOURCE_INVENTORY.md` lists the included source and configuration files.
