# NTIRE 2026 Robust AI-Generated Image Detection

This repository contains my solution for the NTIRE 2026 challenge Robust AI-Generated Image Detection in the Wild.

The task is binary classification: determine whether an image is real or AI-generated under both clean and heavily degraded conditions (compression, blur, noise, and other post-processing).

## Approach

The method uses a late-fusion ensemble of three backbone models:

- EVA-02 Large (input 448×448) — ensemble weight 0.60
- ConvNeXt XXLarge (input 256×256) — ensemble weight 0.20
- BEiT Large (input 512×512) — ensemble weight 0.20

Each model applies test-time augmentation (horizontal flip). For a given input, the model evaluates the original and flipped images, averages their logits, applies sigmoid to obtain a probability, and the per-model probabilities are fused with the weights above.

This combination leverages complementary inductive biases: ConvNeXt for local texture and translational robustness, and transformer-based EVA-02/BEiT for global context.

## Training strategy

Training is performed per architecture with mixed precision and validation AUC tracking. The dataset pipeline applies aggressive augmentations to improve robustness:

- Random resized crop
- JPEG compression (quality range 30–90)
- Gaussian blur
- Gaussian noise
- Horizontal flip
- Random brightness/contrast
- ImageNet normalization

A 95/5 random split is used for train/validation inside the training scripts.

## Workflow

1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Download and unpack challenge data

```bash
bash run_vast.sh
```

3. Train ensemble members (separate processes)

```bash
python train_eva02.py
python train_convnext_xxlarge.py
python train_beit_large.py
```

4. Run inference (per-model) or use the submission runner. For variable-size images set `--batch_size 1`:

```bash
python submission/run_submission.py --images_dir /path/to/images --out_dir /path/to/out --batch_size 1 --device cuda
```

5. Build final ensemble CSV

```bash
python predict_ensemble.py
```

6. Validate CSV format

```bash
python check_submission.py predictions/submission_hard.csv
```

## Official test performance

- Clean Hard ROC-AUC: 0.9257
- Robust Hard ROC-AUC: 0.7316
