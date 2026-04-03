# Robust Multi-Architecture Ensemble Submission

This is a complete submission for the NTIRE 2026: Robust AI-Generated Image Detection in the Wild Challenge.

The model utilizes a late-fusion ensemble of three distinct architectures (EVA-02 Large, ConvNeXt XXLarge, and BEiT Large). It handles dynamic test-time resizing (448, 256, 512), applies Test-Time Augmentation (TTA) via horizontal flipping, and aggregates the predictions using a 60/20/20 weighted average.

## Interface

Required interface:
`Model(device, model_data_dir)`
`predict(images) -> torch.Tensor`

Input:
- `images`: torch.Tensor `[B, C, H, W]` in `[0,1]`

Output:
- `scores`: torch.Tensor `[B]` scores in `[0,1]`

## Files

```text
submission.zip
├─ README.md
├─ run_submission.py
├─ submission.csv
├─ paper/
│  ├─ method.pdf
│  └─ method_architecture.pdf
├─ src/
│  ├─ base_model.py
│  └─ model.py
├─ weights/
│  ├─ best_loss_eva02_large.pth
│  ├─ best_loss_convnext_xxl.pth
│  └─ best_loss_beit_large.pth
└─ docker/
   ├─ Dockerfile
   └─ requirements.txt
```

## Local Evaluation & Docker Instructions

To reproduce the environment and evaluate the submission locally using Docker, follow these steps.

### 1. Build the Docker Image

Navigate to the root of the unzipped submission folder and build the image:

```bash
docker build -t my_submission:latest -f docker/Dockerfile .
```

### 2. Run the Evaluation

Because the `run_submission.py` script provided by the organizers relies on `torch.stack()` to create batches before passing them to the model, it will crash if the images in the test directory have varying spatial resolutions (for example, standard "in the wild" images).

To prevent `torch.stack` from throwing a size mismatch error on dynamically sized images, set the batch size to `1` so it processes them sequentially. The `model.py` script will automatically handle resizing the tensor to the specific resolutions required by the ensemble.

```bash
docker run --rm -it --gpus all --network none \
  -v /path/to/submission:/workspace \
  -v /path/to/test_images:/images:ro \
  -v /path/to/test_output:/out \
  my_submission:latest \
  --images_dir /images \
  --out_dir /out \
  --save_every 200 \
  --device cuda \
  --batch_size 1
```

Note: If the evaluation dataset consists of pre-cropped, uniformly sized images, `--batch_size` can be safely increased to utilize the full VRAM.
