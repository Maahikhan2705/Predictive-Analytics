# Predictive Analytics Using Historical Data

A GPU-accelerated Machine Learning pipeline built using **NVIDIA RAPIDS (cuML, cuDF, cuPy)** and designed to run in Google Colab. This model processes historical e-commerce data from the *Amazon Unlocked Mobile* dataset to perform high-speed Sentiment Analysis, predicting consumer satisfaction directly from customer reviews.

## Model Performance

- **Training Samples:** 305,612
- **Testing Samples:** 76,403
- **Overall Accuracy:** 78.99%

## Features

- **End-to-End GPU Acceleration:** Utilizes cuDF for hardware-accelerated data manipulation and cuML for pipeline training, eliminating CPU bottlenecks.
- **Custom Dense Transformation:** Employs a custom pipeline layer (`DenseTransformer`) to bridge text vectorization and parallelized random forest structures directly within GPU memory.
- **Robust Preprocessing:** Automatically filters neutral content and standardizes numerical review criteria into clean binary targets (Positive vs. Negative sentiment).

## Installation & Setup

To execute this repository on a GPU-accelerated cloud instance like Google Colab, you must explicitly enable your hardware accelerator:

1. In your Colab notebook menu, select **Runtime** > **Change runtime type**.
2. Under *Hardware accelerator*, select **T4 GPU** (or any available GPU resource).
3. Click **Save**.
