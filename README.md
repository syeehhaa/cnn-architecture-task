# CNN Vision Architectures — Detection, Segmentation & Reconstruction

A comparative study of convolutional neural network architectures across three computer vision tasks: object detection, semantic segmentation, and image reconstruction.

## Overview

Four experiments comparing six model architectures across three datasets:

| Task | Models compared | Dataset |
|---|---|---|
| Object detection | YOLOv8n vs. Faster R-CNN | PASCAL VOC 2007 |
| Semantic segmentation | FCN-8s vs. U-Net | CamVid |
| Image reconstruction | DAE vs. VAE | CelebA faces |
| Integration | Combined pipeline + ablation studies | All above |

## Results summary

| Model | Task | Score | Params (M) | Inference |
|---|---|---|---|---|
| **YOLOv8n** | Detection | 0.7006 mAP@0.5 | 3.0 | 20.4 ms |
| Faster R-CNN | Detection | 0.1950 mAP@0.5 | 41.4 | 91.0 ms |
| FCN-8s | Segmentation | 0.5035 mIoU | 33.7 | 20.0 ms |
| **U-Net** | Segmentation | 0.5131 mIoU | 13.4 | 15.0 ms |
| DAE | Reconstruction | 0.7043 SSIM | 5.3 | 5.0 ms |
| **VAE** | Reconstruction | 0.7234 SSIM | 7.4 | 6.0 ms |

**Key findings:**
- YOLOv8n delivers the fastest, most efficient real-time detection (4.5× faster than Faster R-CNN)
- Transfer learning (COCO-pretrained backbone) had a larger impact on detection accuracy than architecture choice alone
- U-Net's skip connections consistently outperformed FCN-8s on fine-grained segmentation classes (poles, pedestrians)
- VAE produced sharper reconstructions and supports image generation; DAE remained more stable under heavy noise

## Tasks in detail

### 1. Object detection (YOLO vs. Faster R-CNN)
Single-stage vs. two-stage detector comparison, including transfer learning and layer-freezing ablation studies on PASCAL VOC 2007.

### 2. Semantic segmentation (FCN-8s vs. U-Net)
Pixel-level classification on urban driving scenes (CamVid), including a downstream "driving safety score" application.

### 3. Image reconstruction (DAE vs. VAE)
Denoising and generative modeling on CelebA face crops, including β-VAE ablation and latent-space interpolation.

### 4. Integration & comparative analysis
Combined detection → crop → noise injection → reconstruction pipeline, with Grad-CAM visualizations for model interpretability.

## Tech stack

- Python, PyTorch
- YOLOv8 (Ultralytics), torchvision (Faster R-CNN)
- Custom FCN-8s, U-Net, DAE, VAE implementations

## Repository structure

```
.
├── notebooks/      # Jupyter notebooks per task
├── src/            # Model architectures, training, evaluation scripts
├── reports/        # Full write-up / presentation (PDF)
└── outputs/        # Generated visualizations, sample predictions
```

## Author

Syaikha Amirah Zikrina — Faculty of Computer Science, Universitas Indonesia
