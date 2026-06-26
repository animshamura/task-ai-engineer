# CIFAR-10 ResNet Example

A PyTorch project for training and evaluating a ResNet-style model on the CIFAR-10 dataset.

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` contains:

- `torch`
- `torchvision`
- `pillow`

## Training

Run:

```bash
python train.py
```

This script:

- downloads CIFAR-10 into `./data`
- uses data augmentation for training with random crop and horizontal flip
- normalizes images using CIFAR-10 mean and std
- trains a ResNet-style model for 20 epochs
- saves weights to `cifar10_resnet.pth`
- saves metrics to `metrics.json`

Training details:

- batch size: `128`
- optimizer: `AdamW`
- initial learning rate: `0.003`
- weight decay: `1e-4`
- scheduler: `OneCycleLR`

The model is evaluated on the CIFAR-10 test set after each epoch and prints training loss, test loss, and test accuracy.

## Inference

After training, run:

```bash
python app.py path/to/image.jpg
```

This script:

- loads `cifar10_resnet.pth`
- converts the image to RGB
- resizes it to `32x32`
- applies the same CIFAR-10 normalization used during training
- returns a class prediction and confidence score

Example output:

```text
==============================
 Prediction for: image.jpg
==============================
Class:      TRUCK
Confidence: 86.73%
==============================
```

## Files

- `model.py` — ResNet-style model definition with residual blocks.
- `train.py` — CIFAR-10 training and evaluation pipeline.
- `app.py` — single-image classification inference.
- `requirements.txt` — Python dependencies.
- `set.py` — auxiliary helper script.

## Notes

- The model uses CIFAR-10 input normalization values:
  - mean: `(0.4914, 0.4822, 0.4465)`
  - std: `(0.2023, 0.1994, 0.2010)`
- GPU support is automatic if `torch.cuda.is_available()` returns true.
- If `cifar10_resnet.pth` is missing, run `python train.py` first.
- Valid prediction classes: plane, car, bird, cat, deer, dog, frog, horse, ship, truck.
