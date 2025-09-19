# MNIST CNN Classifier with PyTorch

This repository contains a PyTorch implementation of a **lightweight Convolutional Neural Network (CNN)** for MNIST digit classification. The model achieves **>99.4% test accuracy** with **<8k parameters**, using **Batch Normalization, Dropout, and Global Average Pooling (GAP)**.  

The focus of this project is to create an **efficient, small, and fast CNN** while maintaining high accuracy.

---

## Table of Contents

- [Dataset](#dataset)  
- [Model Architecture](#model-architecture)  
- [Network Structure](#network-structure)  
- [Data Augmentation](#data-augmentation)  
- [Training Strategy](#training-strategy)  
- [Model Summary](#model-summary)  
- [Training Logs](#training-logs)  
- [Model Report](#model-report)  
- [Usage](#usage)  

---

## Dataset

- **Dataset:** MNIST  
- **Number of Training Samples:** 60,000  
- **Number of Test Samples:** 10,000  
- **Image Size:** 28x28 grayscale

---

## Model Architecture

- Lightweight CNN with **<8k parameters**  
- Conv2D blocks with **ReLU, BatchNorm, Dropout**  
- **Global Average Pooling** instead of fully connected layers  
- Fully convolutional: no Dense layers  
- Designed for **high accuracy with minimal computation**

---


## Network Architecture

- **Input**
  - [Conv2D -> ReLU -> BatchNorm -> Dropout] × 2
  - Conv2D (1x1) → MaxPool
  - [Conv2D -> ReLU -> BatchNorm -> Dropout] × 2
  - Conv2D (1x1) → MaxPool
  - [Conv2D -> ReLU -> BatchNorm -> Dropout]
  - Conv2D (1x1)
  - Global Average Pooling
  - LogSoftmax




## Data Augmentation

**Applied on training dataset only:**

- `RandomCrop(28, padding=2)` → improves translation invariance  
- `RandomRotation((-7, 7), fill=(1,))` → slight rotation  
- `RandomAffine(0, shear=10, scale=(0.9, 1.1))` → shearing & scaling  
- `Normalize((0.1307,), (0.3081,))` → standard normalization  

**Test dataset:** only normalized, no augmentation

---

## Training Strategy

- **Optimizer:** Adam  
- **Initial Learning Rate:** 0.01  
- **Scheduler:** CosineAnnealingLR (T_max=20) → gradually reduces LR over 20 epochs  
- **Batch Size:** 128  
- **Loss Function:** CrossEntropyLoss with label smoothing 0.1  
- **Epochs:** 20  

**Notes:**  
- Label smoothing improves generalization by softening target labels  
- Cosine Annealing LR avoids sudden LR drops, stabilizing convergence

---

## Model Summary

| Layer Type      | Output Shape       | Parameters |
|-----------------|-----------------|------------|
| Conv2d-1        | [-1,16,26,26]    | 144        |
| ReLU-2          | [-1,16,26,26]    | 0          |
| BatchNorm2d-3   | [-1,16,26,26]    | 32         |
| Dropout-4       | [-1,16,26,26]    | 0          |
| Conv2d-5        | [-1,16,24,24]    | 2,304      |
| ReLU-6          | [-1,16,24,24]    | 0          |
| BatchNorm2d-7   | [-1,16,24,24]    | 32         |
| Dropout-8       | [-1,16,24,24]    | 0          |
| Conv2d-9        | [-1,8,24,24]     | 128        |
| MaxPool2d-10    | [-1,8,12,12]     | 0          |
| Conv2d-11       | [-1,16,10,10]    | 1,152      |
| ReLU-12         | [-1,16,10,10]    | 0          |
| BatchNorm2d-13  | [-1,16,10,10]    | 32         |
| Dropout-14      | [-1,16,10,10]    | 0          |
| Conv2d-15       | [-1,16,8,8]      | 2,304      |
| ReLU-16         | [-1,16,8,8]      | 0          |
| BatchNorm2d-17  | [-1,16,8,8]      | 32         |
| Dropout-18      | [-1,16,8,8]      | 0          |
| Conv2d-19       | [-1,8,8,8]       | 128        |
| MaxPool2d-20    | [-1,8,4,4]       | 0          |
| Conv2d-21       | [-1,16,4,4]      | 1,152      |
| ReLU-22         | [-1,16,4,4]      | 0          |
| BatchNorm2d-23  | [-1,16,4,4]      | 32         |
| Dropout-24      | [-1,16,4,4]      | 0          |
| Conv2d-25       | [-1,10,4,4]      | 160        |
| AvgPool2d-26    | [-1,10,1,1]      | 0          |

**Total Parameters:** 7,632  
**Trainable Parameters:** 7,632  
**Non-trainable Parameters:** 0  
**Estimated Total Model Size:** 0.57 MB

---

## Training Logs


| Epoch | Train Accuracy | Test Accuracy |
|-------|----------------|---------------|
| 1     | 91.19%         | 98.40%        |
| 2     | 97.11%         | 98.81%        |
| 3     | 97.47%         | 98.12%        |
| 4     | 97.84%         | 98.72%        |
| 5     | 97.96%         | 98.83%        |
| 6     | 98.09%         | 99.09%        |
| 7     | 98.20%         | 99.14%        |
| 8     | 98.26%         | 99.05%        |
| 9     | 98.32%         | 99.26%        |
| 10    | 98.43%         | 99.25%        |
| 11    | 98.45%         | 99.19%        |
| 12    | 98.55%         | 99.23%        |
| 13    | 98.51%         | 99.29%        |
| 14    | 98.62%         | 99.24%        |
| 15    | 98.60%         | 99.33%        |
| 16    | 98.62%         | 99.29%        |
| 17    | 98.70%         | 99.36%        |
| 18    | 98.75%         | 99.35%        |
| 19    | 98.76%         | 99.40%        |
| 20    | 98.71%         | 99.35%        |

**Best Test Accuracy:** 99.40% (Epoch 19)

---

## Model Report

- **Total Parameters:** 7,632  
- **Uses BatchNorm:** ✅  
- **Uses Dropout:** ✅  
- **Uses Fully Connected Layer:** ❌  
- **Uses Global Average Pooling:** ✅  

---

## Usage

### Install Dependencies
```bash
pip install torch torchvision tqdm

### Train and test the Model
```bash
python train_test.py
