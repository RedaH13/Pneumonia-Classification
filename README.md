# ChestMNIST Pneumonia Detection 🫁

**Author:** Hadarbach Med Reda

## 📌 Project Overview
This repository contains a Deep Learning pipeline for detecting pneumonia from chest X-ray images. It utilizes the **ChestMNIST** dataset (a subset of MedMNIST) and frames the problem as a binary classification task (Pneumonia vs. Healthy). 

Due to the highly imbalanced nature of medical datasets, this project implements a **Custom Convolutional Neural Network (CNN)** with an overridden training loop to manually handle class weights and gradient stability.

## ⚙️ Key Features
* **Custom Training Loop:** Overrides the standard TensorFlow `train_step` for fine-grained control over backpropagation.
* **Class Imbalance Handling:** Calculates and applies a dynamic `pos_weight` (~42.62) to the Binary Cross-Entropy loss function to penalize the model heavily for missing rare pneumonia cases.
* **Gradient Clipping:** Implements `tf.clip_by_norm` to prevent exploding gradients and ensure stable training.
* **Custom Inference Pipeline:** Includes a standalone function to process, resize, normalize, and predict on external `.jpg` or `.png` X-ray images.

## 🛠️ Prerequisites & Installation
To run this notebook, you need Python installed along with the following libraries:

```bash
pip install numpy tensorflow keras Pillow


## 🧠 Model Architecture
The model is a sequential CNN built using tf.keras, designed for 28x28 grayscale images:

Input: (28, 28, 1) Grayscale image.

Conv Block 1: Conv2D (32 filters, 3x3, ReLU) + MaxPooling2D (2x2).

Conv Block 2: Conv2D (64 filters, 3x3, ReLU) + MaxPooling2D (2x2).

Classification Head: Flatten + Dropout (0.5 for regularization).

Output Layer: Dense (1 neuron, Sigmoid activation) outputting a probability between 0.0 and 1.0.
