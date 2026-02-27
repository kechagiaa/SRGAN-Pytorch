# SRGAN — Super-Resolution Generative Adversarial Network (PyTorch)

A 4× image super-resolution model built from scratch in PyTorch, trained on the DF2K dataset (DIV2K + Flickr2K, 3550 images). This project implements the architecture from [Ledig et al. (2017)](https://arxiv.org/abs/1609.04802) with improvements including PixelShuffle upsampling and perceptual (VGG19) loss.

> **Background:** This started as a university project in 2023 that didn't work — the model produced yellow-tinted noise and losses were stuck at ln(2). I revisited it in 2026, diagnosed every bug, and rebuilt it into a functioning super-resolution pipeline. The full story is documented below.

---

## Architecture

### Generator (1.55M parameters)

The generator takes a 128×128 input and produces a 512×512 output through three stages:

**Feature extraction** — a 9×9 convolution maps 3 RGB channels to 64 feature maps, followed by PReLU activation.

**Residual learning** — 16 residual blocks, each containing two 3×3 convolutions with batch normalization and a PReLU between them. A skip connection adds the block's input to its output, so each block only needs to learn the *residual* (the difference from identity). This makes deep networks much easier to train — gradients flow directly through the skip connections. Gradient checkpointing is applied per residual block to reduce GPU memory usage at the cost of recomputation during backprop.

**Upsampling** — two PixelShuffle blocks provide 4× spatial upscaling (128→256→512). Each block uses a convolution to expand channels by 4× (64→256), then `nn.PixelShuffle(2)` rearranges those extra channels into spatial dimensions. This is a *learned* upsampling — unlike nearest-neighbor or bilinear interpolation, the network learns how to fill in the missing pixels through the convolution weights. A final 9×9 convolution maps back to 3 RGB channels, and Tanh constrains the output to [-1, 1].

### Discriminator (~541M parameters)

The discriminator backbone is 8 convolutional blocks with progressive channel growth (64→128→256→512) and stride-2 downsampling. The spatial feature map is then flattened and passed through two fully-connected layers (`Linear(flat_size, 1024)` → `Linear(1024, 1)`), producing a single real/fake score per image.

> **Note:** This is the current implementation. The flat_size is computed dynamically at init time by running a dummy forward pass, making the architecture input-resolution-aware. See [Future Work](#future-work) for the planned PatchGAN replacement.

### Perceptual Loss (VGG19 Feature Extractor)

A frozen, pretrained VGG19 network extracts features up to the third block's last convolutional layer (layer index 11). The MSE between VGG features of the generated and real images forms the perceptual/content loss. This pushes the generator to produce images that match the semantic content of the target, not just pixel values. Input images are un-normalized from [-1, 1] to [0, 1], then normalized with ImageNet statistics before being passed to VGG.

### Loss Functions

The total generator loss combines two objectives:

```
L_G = L_adversarial + 0.006 × L_content
```

- **L_adversarial**: BCEWithLogitsLoss between the discriminator's score on generated images and a label of 1 (i.e., "fool the discriminator into thinking these are real")
- **L_content**: MSE between VGG19 features of generated and real HR images (perceptual similarity)

The discriminator is trained with standard BCE on real images (label=1) and generated images (label=0), averaged.

---

## Dataset

**DF2K-Bicubic** — a merged dataset of [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and [Flickr2K](https://github.com/LimBee/NTIRE2017), totaling 3550 HR/LR image pairs at 4× downscaling. Images are resized to 512×512 (HR) and 128×128 (LR) during loading.

The dataset loader matches HR and LR images by filename with automatic suffix stripping (e.g., `000001x4.png` → `000001.png`), with fallback to numeric ID matching. A 67/33 train/validation split is applied with a fixed random seed (42) for reproducibility.

All images are normalized to [-1, 1] via `ToTensor()` followed by `Normalize(mean=0.5, std=0.5)`.

---

## Training

Training uses Adam optimizers (lr=2×10⁻⁴) for both networks with a StepLR scheduler (halve every 50 epochs). Mixed-precision training via `torch.amp` on CUDA, with a CPU fallback when CUDA is unavailable or unusable. The generator is recomputed fresh during its own training step to avoid stale gradient graphs.

The notebook is configured for 300 epochs.

---

## What Went Wrong in 2023 (and How I Fixed It)

The original implementation had several interacting bugs that collectively prevented the model from learning. Here's what I found and fixed:

### 1. Double Sigmoid on the Discriminator

The discriminator ended with `nn.Sigmoid()`, but the loss function was `BCEWithLogitsLoss` which applies sigmoid internally. The double sigmoid squashed all outputs toward 0.5, making the discriminator unable to distinguish real from fake. Both losses sat at ln(2) ≈ 0.693 for every epoch.

**Fix:** Removed `nn.Sigmoid()` from the discriminator, kept `BCEWithLogitsLoss`.

### 2. Nearest-Neighbor Upsampling

The original used `nn.Upsample(mode='nearest')` — a fixed interpolation that produces blocky artifacts and can't learn to fill in detail.

**Fix:** Replaced with `nn.PixelShuffle`, which rearranges extra channels into spatial dimensions. The upsampling is fully learned through the preceding convolution weights.

### 3. Broken Image Pairing

`os.listdir()` returns files in arbitrary filesystem order. The HR and LR directories could pair completely unrelated images, meaning the model was training on random associations.

**Fix:** Rewrote the dataset class to match images by filename with sorted listings and suffix-aware matching.

### 4. Missing VGG Normalization

VGG19 expects ImageNet-normalized inputs ([0.485, 0.456, 0.406] mean, [0.229, 0.224, 0.225] std). Raw [0, 1] tensors were fed directly, producing meaningless features. The perceptual loss wasn't guiding the generator at all.

**Fix:** Added proper ImageNet normalization in the VGG feature extractor, with an un-normalization step from [-1, 1] → [0, 1] first. Froze all VGG parameters and set to eval mode.

### 5. No Output Activation

The generator's output was unconstrained while the data lived in [0, 1]. The network wasted capacity learning to clip itself into range.

**Fix:** Added `nn.Tanh()` output activation and normalized all data to [-1, 1] to match.

### 6. Insufficient Capacity and Training

5 residual blocks (paper uses 16) and 5 training epochs on 3350 images.

**Fix:** 16 residual blocks, 300 epochs, content loss weight adjusted from 0.001 to 0.006 per the original paper's recommendations.

---

## Results

### Training Metrics (100 epochs, pre-PatchGAN)

| Epoch | G Loss | D Loss |
|-------|--------|--------|
| 1     | 69.60  | 1.855  |
| 25    | 83.36  | 0.367  |
| 50    | 43.78  | 0.397  |
| 75    | 31.06  | 0.342  |
| 100   | 25.83  | 0.282  |

**Validation (100 epochs):** PSNR 13.56 dB / SSIM 0.2166 — both networks training, outputs recognizable but heavy checkerboard artifacts from discriminator imbalance.

---

## Future Work

### PatchGAN Discriminator

The most significant planned improvement is replacing the current flatten + linear discriminator head with a PatchGAN architecture. Instead of a single real/fake score per image, the discriminator would output a spatial grid (e.g., 32×32), where each cell scores a local ~70×70 pixel patch. This provides localized gradient feedback — the generator learns *where* an image looks fake, not just *that* it does.

Concretely, this means removing the `nn.Flatten()`, `nn.Linear(flat_size, 1024)`, and `nn.Linear(1024, 1)` layers from the discriminator and replacing them with a single `nn.Conv2d(512, 1, kernel_size=3, padding=1)`. The training loop would also need updating: scalar labels `(batch_size,)` would be replaced with patch-shaped label tensors matching the output grid.

This change would drop the discriminator from ~541M parameters to ~4.4M, eliminating the current parameter imbalance that causes checkerboard artifacts.

### Discriminator Parameter Imbalance

Related to the above — the current discriminator's `Linear(flat_size, 1024)` layer alone accounts for ~537M parameters against the generator's 1.55M. This imbalance allows the discriminator to overwhelm the generator early in training, producing vanishing gradients for the generator. The PatchGAN replacement addresses this directly.

### ESRGAN-style Improvements

Possible further upgrades drawing from [Wang et al. (2018)](https://arxiv.org/abs/1809.00219): removing batch normalization from residual blocks, using Residual-in-Residual Dense Blocks (RRDB), and a Relativistic adversarial loss that trains the generator to produce images that look *more real than* the HR ground truth rather than simply real.

---

## Project Structure

```
SRGAN_upscaler/
├── ph5019.ipynb          # Main training notebook
├── data/
│   └── DF2K-bicubic/
│       ├── hr/           # 512×512 high-resolution images
│       └── x4/           # 128×128 low-resolution (4× bicubic)
├── README.md
└── requirements.txt
```

---

## Requirements

```
torch >= 2.0
torchvision
torchmetrics
torchsummary
opencv-python
numpy
matplotlib
tqdm
```

---

## Usage

### Training

```bash
# Set dataset path (default: data/DF2K-bicubic)
export DF2K_ROOT="path/to/DF2K-bicubic"

# Run the notebook
jupyter notebook ph5019.ipynb
```

### Inference

```python
import torch
from torchvision import transforms

# Load trained generator
G = Generator(num_res_blocks=16)
G.load_state_dict(torch.load("generator.pth"))
G.eval()

# Prepare input (128×128 → 512×512)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

lr_image = transform(your_image).unsqueeze(0)
with torch.no_grad():
    sr_image = G(lr_image)
    sr_image = sr_image * 0.5 + 0.5  # back to [0, 1]
```

---

## References

1. Ledig, C., Theis, L., Huszár, F., et al. (2017). *Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network.* [arXiv:1609.04802](https://arxiv.org/abs/1609.04802)
2. Wang, X., Yu, K., Wu, S., et al. (2018). *ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks.* [arXiv:1809.00219](https://arxiv.org/abs/1809.00219)
3. Isola, P., Zhu, J., Zhou, T., Efros, A. (2017). *Image-to-Image Translation with Conditional Adversarial Networks.* [arXiv:1611.07004](https://arxiv.org/abs/1611.07004) — PatchGAN discriminator
4. Shi, W., Caballero, J., Huszár, F., et al. (2016). *Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network.* [arXiv:1609.05158](https://arxiv.org/abs/1609.05158) — PixelShuffle

---
