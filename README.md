# Skin Cancer Classification - HAMVisionNet

![Python](https://img.shields.io/badge/Python-3.11-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange) ![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-red) ![License](https://img.shields.io/badge/License-Proprietary-green) ![Accuracy](https://img.shields.io/badge/Accuracy-93%25-brightgreen)

This repository contains **two complete implementations** of a **skin lesion classification pipeline** using the **HAM10000 dataset**: one in **TensorFlow 2.20** and one in **PyTorch 2.8.0**.  

Both implementations handle class imbalance, data augmentation, and provide model training and evaluation pipelines.  

---

## 📁 Repository Structure
```yaml
HAMVisionNet/
├── LICENSE
├── README.md
├── pytorch_hamvisionnet.ipynb # Full PyTorch 2.8.0 pipeline
├── tensorflow_hamvisionnet.ipynb # Full TensorFlow 2.20 pipeline
```

---

## 📌 Dataset

We used the **Skin Cancer 10000 (HAM10000) dataset** from Kaggle:  
[Open Kaggle Dataset](https://www.kaggle.com/datasets/ahmedmbarekprime/skin-cancer-10000)

- The notebooks include preprocessing, class balancing, and augmentation.  
- Both pipelines use identical preprocessing and image sizes (300×300).  

---

## 🚀 Releases

You can download the **pre-trained models** from the [**Releases**](https://github.com/ahmedmbarektorjmen/HAMVisionNet/releases) page:

| Framework     | File Name                       |
|---------------|---------------------------------|
| PyTorch 2.8.0 | `skin_cancer.pth`       |
| TensorFlow 2.20 | `skin_cancer.keras`        |

---

## 📝 Notebooks

### 1. `pytorch_hamvisionnet.ipynb`
- Full PyTorch 2.8.0 implementation.  
- Uses `DenseNet121` pretrained on ImageNet.  
- Mixed precision training with GPU support.  
- Checkpointing, class weighting, and evaluation with classification reports.  

### 2. `tensorflow_hamvisionnet.ipynb`
- Full TensorFlow 2.20 implementation.  
- Uses `DenseNet121` pretrained on ImageNet.  
- Class balancing and augmentation using `ImageDataGenerator`.  
- Automatic checkpointing and evaluation with classification reports.  

---

## ✅ Features

- Class balancing with augmentation for imbalanced datasets.  
- DenseNet121 backbone pre-trained on ImageNet.  
- Training and evaluation pipelines in **PyTorch 2.8.0** and **TensorFlow 2.20**.  
- GPU acceleration support.  
- Detailed classification reports with **precision, recall, F1-score** per class.  

---

## ⚙️ Quick Start

### PyTorch 2.8.0

```python
import torch
from torchvision import models
import torch.nn as nn

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model architecture
model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
num_classes = 7  # adjust based on your dataset
in_features = model.classifier.in_features
model.classifier = nn.Linear(in_features, num_classes)
model = model.to(device)

# Load pre-trained weights
checkpoint_path = "skin_cancer_pytorch.pth"
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print("✅ PyTorch model loaded successfully!")
```


### TensorFlow 2.20
```python
import tensorflow as tf
from tensorflow.keras.models import load_model

# Load pre-trained model
model_path = "skin_cancer_tf.keras"
model = load_model(model_path)

print("✅ TensorFlow model loaded successfully!")

# Example prediction on a single image
# img = tf.keras.utils.load_img("path_to_image.jpg", target_size=(300, 300))
# img_array = tf.keras.utils.img_to_array(img)[tf.newaxis, ...] / 255.0
# predictions = model.predict(img_array)
# print(predictions)
```
Both models are ready for evaluation or inference immediately after loading.

## 📜 License
This project is licensed under my proprietary License — see the [**LICENSE**](https://github.com/ahmedmbarektorjmen/HAMVisionNet/blob/main/LICENSE) file for details.