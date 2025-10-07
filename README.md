# 🍎 Fruit Classification with EfficientNetB0 Fine-Tuning

A powerful deep learning project that leverages transfer learning with EfficientNetB0 to classify 78 different types of fruits with exceptional accuracy. This implementation demonstrates advanced fine-tuning techniques and achieves **99.5% validation accuracy** on the Fruits-360 dataset.

## 📋 Description

This project implements a **fine-tuned EfficientNetB0 convolutional neural network** for multi-class fruit classification. By utilizing transfer learning from ImageNet pre-trained weights and strategically unfreezing specific layers, the model achieves state-of-the-art performance on fruit recognition tasks.

**Key Highlights:**
- 🎯 **99.5% validation accuracy** after 10 epochs
- 🔄 Strategic layer-wise fine-tuning for optimal performance
- 📊 78 different fruit classes classification
- 🖼️ Advanced data augmentation pipeline
- ⚡ Efficient training with GPU acceleration

**Problem Statement:**  
Automated fruit classification has applications in agriculture, retail automation, inventory management, and quality control systems. This project provides a robust solution for real-time fruit recognition.

## 📚 Table of Contents

- [Installation / Setup](#-installation--setup)
- [Usage](#-usage)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Model Architecture](#-model-architecture)
- [Training Strategy](#-training-strategy)
- [Results](#-results)
- [Dataset](#-dataset)
- [License](#-license)
- [Contact / Author Info](#-contact--author-info)

## 🚀 Installation / Setup

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (recommended for faster training)
- Kaggle account (for dataset access)

### Step-by-Step Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/anasemadsayed/Fine-Tuning-EfficientNetB0-Classification-task.git
   cd Fine-Tuning-EfficientNetB0-Classification-task
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install required dependencies**
   ```bash
   pip install tensorflow numpy matplotlib kagglehub
   ```

4. **Set up Kaggle API credentials**
   - Download your `kaggle.json` from [Kaggle Account Settings](https://www.kaggle.com/account)
   - Place it in `~/.kaggle/` directory
   ```bash
   mkdir ~/.kaggle
   cp kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

5. **Run the Jupyter notebook**
   ```bash
   jupyter notebook fine_tuning(effiecentnetb0).ipynb
   ```

## 💻 Usage

### Quick Start

```python
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configure parameters
IMG_SIZE = 224
BATCH_SIZE = 64
CLASSES = 78

# Load and preprocess data
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=90,
    horizontal_flip=True,
    vertical_flip=True
)

# Create model with fine-tuning
base_model = EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Fine-tune specific layers
base_model.trainable = True
# Freeze early layers, unfreeze later layers...

# Build and compile
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.2),
    Dense(CLASSES, activation='softmax')
])

model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=1e-4),
    metrics=['accuracy']
)

# Train the model
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10
)
```

### Making Predictions

```python
from tensorflow.keras.preprocessing import image
import numpy as np

# Load and preprocess image
img_path = 'path/to/fruit/image.jpg'
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = preprocess_input(img_array)
img_array = np.expand_dims(img_array, axis=0)

# Predict
predictions = model.predict(img_array)
predicted_class = np.argmax(predictions[0])
confidence = np.max(predictions[0])

print(f"Predicted class: {predicted_class}")
print(f"Confidence: {confidence * 100:.2f}%")
```

## ✨ Features

- 🏆 **State-of-the-art Performance** – 99.5% validation accuracy
- 🔄 **Transfer Learning** – Leverages ImageNet pre-trained weights
- 🎨 **Advanced Data Augmentation** – Rotation, flipping, channel shifts
- 🎯 **Strategic Fine-Tuning** – Selective layer unfreezing from `block6d_se_excite`
- 🛡️ **BatchNorm Freezing** – Prevents distribution shift during fine-tuning
- 📉 **Regularization** – Dropout (0.2) to prevent overfitting
- ⚙️ **Optimized Architecture** – GlobalAveragePooling for efficiency
- 📊 **Multi-Class Classification** – Supports 78 different fruit categories
- 💾 **Kaggle Dataset Integration** – Automated dataset download
- 🖥️ **GPU Acceleration** – Optimized for CUDA-compatible GPUs

## 🛠️ Tech Stack

| Technology | Version | Purpose |
|------------|---------|---------|
| **Python** | 3.11+ | Programming language |
| **TensorFlow/Keras** | 2.x | Deep learning framework |
| **EfficientNetB0** | Pre-trained | Base model architecture |
| **NumPy** | Latest | Numerical computing |
| **Matplotlib** | Latest | Visualization |
| **Kagglehub** | Latest | Dataset management |
| **ImageDataGenerator** | Keras | Data augmentation |
| **CUDA/cuDNN** | - | GPU acceleration |

## 🏗️ Model Architecture

### Base Model: EfficientNetB0
EfficientNetB0 is a state-of-the-art CNN that uses compound scaling to balance network depth, width, and resolution.

**Architecture Overview:**
```
Input (224x224x3)
    ↓
EfficientNetB0 Base (Pre-trained on ImageNet)
    ├── Blocks 1-5: Frozen (Feature extraction)
    └── Block 6d onwards: Fine-tuned
    ↓
GlobalAveragePooling2D
    ↓
Dropout (0.2)
    ↓
Dense (78 classes, softmax)
    ↓
Output (78-dimensional probability distribution)
```

### Fine-Tuning Strategy

**Layer-wise Configuration:**
1. **Frozen Layers** (Blocks 1-6c): Preserve low-level features learned from ImageNet
2. **Trainable Layers** (Block 6d onwards): Adapt high-level features to fruit classification
3. **BatchNormalization**: Kept frozen to maintain stable statistics

```python
# Fine-tuning logic
set_trainable = False
for layer in base_model.layers:
    if layer.name == 'block6d_se_excite':
        set_trainable = True
    if set_trainable:
        if not isinstance(layer, BatchNormalization):
            layer.trainable = True
        else:
            layer.trainable = False
    else:
        layer.trainable = False
```

## 📈 Training Strategy

### Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| **Learning Rate** | 1e-4 | Small LR for stable fine-tuning |
| **Batch Size** | 64 | Balance between speed and memory |
| **Epochs** | 10 | Sufficient for convergence |
| **Optimizer** | Adam | Adaptive learning rate |
| **Loss Function** | Categorical Crossentropy | Multi-class classification |
| **Dropout Rate** | 0.2 | Regularization |

### Data Augmentation

**Training Augmentations:**
- ✅ Random rotation (±90°)
- ✅ Horizontal flipping
- ✅ Vertical flipping
- ✅ Channel shift (±100)
- ✅ Nearest fill mode

**Validation:**
- ✅ Only preprocessing (no augmentation)

### Training Process

```python
EPOCHS = 10
history = model.fit(
    train_generator,
    validation_data=val_generator,
    steps_per_epoch=train_generator.n // BATCH_SIZE,
    validation_steps=val_generator.n // BATCH_SIZE,
    epochs=EPOCHS
)
```

## 📊 Results

### Performance Metrics

| Metric | Training | Validation |
|--------|----------|------------|
| **Final Accuracy** | 98.44% | **99.52%** |
| **Final Loss** | 0.0496 | 0.0158 |
| **Best Validation Accuracy** | - | **99.53%** (Epoch 9) |

### Training Progress

| Epoch | Train Acc | Train Loss | Val Acc | Val Loss |
|-------|-----------|------------|---------|----------|
| 1 | 42.88% | 2.3612 | 96.93% | 0.1308 |
| 3 | 92.30% | 0.2506 | 98.97% | 0.0445 |
| 5 | 96.20% | 0.1242 | 99.22% | 0.0280 |
| 7 | 97.79% | 0.0760 | 99.47% | 0.0171 |
| 10 | 98.44% | 0.0496 | **99.52%** | 0.0158 |

### Key Observations

- 🎯 Rapid convergence in first epoch (42% → 96% validation accuracy)
- 📈 Consistent improvement throughout training
- ✅ No overfitting observed (validation > training accuracy)
- ⚡ Efficient training with strategic fine-tuning

## 📦 Dataset

### Fruits-360 Dataset

**Source:** [Kaggle - Fruits-360](https://www.kaggle.com/moltean/fruits)

**Statistics:**
- 🖼️ **Training Images:** 26,219
- 🖼️ **Validation Images:** 13,111
- 🏷️ **Classes:** 78 different fruit types
- 📏 **Original Size:** Variable (resized to 224x224)
- 🎨 **Format:** RGB images

**Dataset Structure:**
```
fruits-360/
├── Training/
│   ├── Apple Braeburn/
│   ├── Apple Golden/
│   ├── Banana/
│   └── ... (75 more classes)
└── Validation/
    ├── Apple Braeburn/
    ├── Apple Golden/
    ├── Banana/
    └── ... (75 more classes)


```

## 📬 Contact / Author Info

**Anas emad sayed** 


- 🐙 **GitHub:** @anasemadsayed
- 💼 **LinkedIn:** https://www.linkedin.com/in/anas-emad-mousa
- 📧 **Email:** anasemadmousa.com



---

## 🎓 Learning Resources

Want to learn more about transfer learning and EfficientNet?

- 📚 [EfficientNet: Rethinking Model Scaling](https://arxiv.org/abs/1905.11946)
- 📚 [Transfer Learning Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)
- 📚 [Fine-tuning Best Practices](https://keras.io/guides/transfer_learning/)

---

⭐ **If you found this project helpful, please give it a star!**


