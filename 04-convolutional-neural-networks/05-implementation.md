# 5. Practical CNN Implementation

**Project:** cat-vs-dog image classification with TensorFlow/Keras.

## 5.1 Workflow

1. Set up Python and TensorFlow.
2. Prepare a cat-and-dog dataset.
3. Load and preprocess images.
4. Build a CNN.
5. Train the model.
6. Monitor training and validation loss.
7. Evaluate accuracy.
8. Predict classes for new images.
9. Save and reload the trained model.

## 5.2 Suggested project structure

```
cnn-image-classification/
├── dataset/
│   ├── train/
│   │   ├── cats/
│   │   └── dogs/
│   └── validation/
│       ├── cats/
│       └── dogs/
├── notebooks/
│   └── cnn_experiment.ipynb
├── models/
│   └── cnn_model.keras
├── src/
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   └── predict.py
└── README.md
```

## 5.3 Code

```bash
pip install tensorflow matplotlib pillow
```

**Load data** (`src/data_loader.py`)

```python
from tensorflow import keras

IMG_SIZE = (128, 128)
BATCH = 32

def load_datasets():
    train = keras.utils.image_dataset_from_directory(
        "dataset/train", image_size=IMG_SIZE, batch_size=BATCH, label_mode="binary")
    val = keras.utils.image_dataset_from_directory(
        "dataset/validation", image_size=IMG_SIZE, batch_size=BATCH, label_mode="binary")
    return train, val
```

Classes are labeled alphabetically: `cats` = 0, `dogs` = 1.

**Model** (`src/model.py`)

```python
from tensorflow import keras
from tensorflow.keras import layers

def build_model():
    return keras.Sequential([
        keras.Input(shape=(128, 128, 3)),
        layers.Rescaling(1.0 / 255),
        layers.RandomFlip("horizontal"),            # light data augmentation

        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ])
```

![Cats vs. Dogs Keras CNN layer-by-layer architecture](../assets/images/cats-dogs-cnn-model.png)

```mermaid
flowchart LR
    I["Input (128x128x3)"] --> PP["Rescale + RandomFlip"]
    PP --> C1["Conv2D 32 + MaxPool"]
    C1 --> C2["Conv2D 64 + MaxPool"]
    C2 --> C3["Conv2D 128 + MaxPool"]
    C3 --> FL["Flatten"]
    FL --> D1["Dense 128 + Dropout 0.5"]
    D1 --> OUT["Dense 1 (Sigmoid)"]
```

**Train** (`src/train.py`)

```python
from data_loader import load_datasets
from model import build_model

train_ds, val_ds = load_datasets()
model = build_model()
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

history = model.fit(train_ds, validation_data=val_ds, epochs=15)
model.save("models/cnn_model.keras")
```

**Predict** (`src/predict.py`)

```python
import numpy as np
from tensorflow import keras

model = keras.models.load_model("models/cnn_model.keras")

img = keras.utils.load_img("test.jpg", target_size=(128, 128))
x = np.expand_dims(keras.utils.img_to_array(img), axis=0)

prob = model.predict(x)[0][0]
print("dog" if prob > 0.5 else "cat", f"({prob:.2f})")
```

## 5.4 What to look at

- Plot `history.history["loss"]` and `["val_loss"]`. A widening gap means overfitting.
- If it overfits, add more augmentation, more dropout, weight decay, or more data.
- If both losses stay high, the model is underfitting. Try more filters, more epochs, or a different learning rate.
- Try transfer learning (for example MobileNetV2 pretrained on ImageNet) and compare it with your own network.

---
Previous: [Training and Architectures](04-training-and-architectures.md) · Next: [GAN Fundamentals](../05-generative-adversarial-networks/01-gan-fundamentals.md)
