Historical pilot only. The permanent project evaluator and freeze policy are documented in [CNN_FROZEN.md](CNN_FROZEN.md). Do not mix pilot and final CNN scores.

Pilot completed: [results](reports/cnn-pilot/RESULTS.md). Basic controls passed, but model-specific detection remains inconclusive with 20 held-out source groups.

# 1D CNN evaluator pilot

The main evaluator follows the proposal: a CNN that distinguishes natural from generated DNA. Supporting controls test that evaluator; they are not alternative realism scores.

## Architecture

Reuse the unmodified `DilatedResNet1D` class in the published Synthetic Genomes Benchmark, commit `2e2ab3808f4f55db1fbcf22df39610a17f4da1dc` (MIT license). Source: https://github.com/Georgakopoulos-Soares-lab/Synthetic_genomes_benchmark/blob/2e2ab3808f4f55db1fbcf22df39610a17f4da1dc/scripts/classifier/deep_detector_dilated_resnet1d.py

Four one-hot input channels (A/C/G/T) -> initial convolution (64 channels, kernel 15) -> four residual blocks with dilations 1,2,4,8, kernel 7, channels 64/128/128/256 -> average pooling -> 128-unit hidden layer -> one binary logit. Batch normalization and dropout 0.2 follow the published defaults. Architecture reuse does not mean this pilot reproduces the paper's species-level cross-validation protocol.

## Matched data and split

100 source groups: 60 classifier-training, 20 calibration, 20 final-test. Both completed language models receive identical 256-base natural prompts and generate 512-base continuations. The natural continuation paired with each prompt is the real example. Prompts never enter the CNN input.

Training/calibration examples come from upstream LM validation data; final classifier test examples come from upstream LM test data. Every window and generated continuation belonging to a source row stays within one classifier fold. This is not species-level separation. Only ACGT source regions of at least 1280 bases are eligible, so the pilot does not preserve the entire training mixture. Natural rows provide a further 512-base control segment.

Generation uses temperature 1 categorical sampling restricted to A/C/G/T, with no top-k/p or repetition penalties, identical prompts and per-prompt seeds for both sizes. Batched dynamic-length inference is checked against padded fixed-length inference before generation. Tensor-contiguity hooks avoid an upstream batched `.view` failure without changing weights or computations.

## Training and validation

Label 1 means generated, label 0 means natural. A single CNN architecture trains on outputs pooled equally from both generator sizes. Class weights balance the two generated examples against one natural example per group. Random reverse-complement augmentation is used during training; scoring averages the two strand orientations. No length, source tag, filename or model-size feature enters the CNN.

Train three initialization seeds with AdamW at learning rate 0.001 and weight decay 0.0001, at most 60 epochs, early stopping after ten epochs without calibration AUROC improvement. Checkpoint and decision threshold use calibration data only. Final-test source groups never select checkpoints. The primary comparison averages the three seeds' logits; individual-seed AUROCs are also reported. Confidence intervals bootstrap complete prompt groups, retaining paired natural/5M/10M observations.

Controls:
- Natural versus separate adjacent natural DNA, with randomized class assignment within source groups. Its held-out AUROC should be consistent with chance.
- Natural versus base-shuffled copies. A useful detector should recognize this positive control.

AUROC 0.5 means chance; 1 means perfect discrimination. Higher detection AUROC means generated DNA is easier to detect. A sigmoid score is a classifier score, not a biological-function probability.

## Artifacts and commands on Allegro

Data and matched samples: `data/cnn-pilot/`. Checkpoints, controls, confidence intervals and figures: `reports/cnn-pilot/`.

```bash
cd /home/ksong37/cis6200
source scripts/gpu7_env.sh
export TORCH_COMPILE_DISABLE=1
python scripts/test_cnn_evaluator.py
python scripts/train_cnn_evaluator.py
python scripts/score_cnn.py --input data/cnn-pilot/generated-5m.jsonl --output reports/cnn-pilot/rescored-5m.csv
```

This initial 512-base pilot validates the evaluator. It does not yet provide the proposal's 2048-base distance-from-prompt experiment. With only 20 held-out groups, confidence intervals and control results must be reported; no strong model-size conclusion follows from this pilot alone.
