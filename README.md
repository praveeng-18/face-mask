# Real-Time Face Mask Detection System

This repository contains a deep learning-based solution for real-time face mask detection. The system leverages Multi-task Cascaded Convolutional Networks (MTCNN) for high-accuracy face localization and a custom Convolutional Neural Network (CNN) architecture for binary classification.

## Project Overview

The application utilizes a computer vision pipeline that processes live video streams. It detects human faces, crops the regions of interest, and classifies them into two categories: "With Mask" and "Without Mask." The model is built using TensorFlow and Keras, incorporating data augmentation and regularization techniques to ensure robustness across various lighting conditions and facial orientations.



[Image of a convolutional neural network architecture for image classification]


## Technical Architecture

### 1. Model Configuration
The classification model is a sequential CNN consisting of:
* **Feature Extraction:** Three Convolutional layers (32, 64, and 128 filters) with ReLU activation and 2x2 MaxPooling.
* **Regularization:** A Dropout layer (0.5) to mitigate overfitting.
* **Output Layer:** A Dense layer with Sigmoid activation for binary probability mapping.

### 2. Data Preprocessing
Training data is processed using `ImageDataGenerator` with the following augmentations:
* Rescaling (1/255 normalization)
* Rotation (40 degrees)
* Width and Height Shifting (20%)
* Shearing and Zooming (20%)
* Horizontal Flipping

### 3. Face Detection
The system employs the **MTCNN** detector for real-time inference, providing superior performance in identifying facial landmarks compared to standard Haar Cascade classifiers.

---

## Installation and Setup

### Prerequisites
* Python 3.8 or higher
* TensorFlow 2.x
* OpenCV
* MTCNN
* NumPy

### Environment Configuration
Install the required dependencies via pip:

```bash
pip install tensorflow opencv-python mtcnn numpy matplotlib
