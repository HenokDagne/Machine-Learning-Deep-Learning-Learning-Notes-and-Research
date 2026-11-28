# 5. Challenges, Ethics, and a First Practical Lab

## 5.1 Challenges and ethical considerations

| Issue                     | Why it matters                                                                                                        |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| **Dataset bias**          | If training data under-represents some groups or conditions, the model performs worse for them                        |
| **Data privacy**          | Training data can contain personal information that must be protected                                                 |
| **Interpretability**      | Deep models are hard to inspect, which makes errors hard to explain                                                   |
| **Explainable AI**        | Techniques that show *why* a model made a decision, important in regulated fields                                     |
| **Computational cost**    | Training large models needs expensive hardware                                                                        |
| **Energy use**            | Large-scale training has a real environmental footprint                                                               |
| **High-stakes decisions** | Hiring, lending, and healthcare systems can harm people if biased or wrong, so they need auditing and human oversight |

## 5.2 Practical lab: a basic neural network on CIFAR-10

**Steps**

1. Install Python and TensorFlow.
2. Look at the dataset (CIFAR-10: 60,000 color images, 32×32 pixels, 10 classes).
3. Load and preprocess the images.
4. Build a basic neural network.
5. Train it.
6. Evaluate accuracy and loss.
7. Test predictions on new images.

![CIFAR-10 fully connected neural network pipeline](../assets/images/cifar10-mlp-pipeline.png)

```mermaid
flowchart LR
    D["CIFAR-10 (32x32x3)"] --> N["Normalize [0, 1]"]
    N --> F["Flatten (3072)"]
    F --> D1["Dense 256 (ReLU)"]
    D1 --> D2["Dense 128 (ReLU)"]
    D2 --> OUT["Dense 10 (Softmax)"]
```

```bash
pip install tensorflow matplotlib
```

```python
import numpy as np
from tensorflow import keras

# 1. Load data
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# 2. Preprocess: scale pixels to [0, 1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# 3. Build a simple fully connected network
model = keras.Sequential([
    keras.Input(shape=(32, 32, 3)),
    keras.layers.Flatten(),
    keras.layers.Dense(256, activation="relu"),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 4. Train, keeping 10% of training data for validation
history = model.fit(x_train, y_train, epochs=10, batch_size=64, validation_split=0.1)

# 5. Evaluate
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc:.3f}")

# 6. Predict
pred = model.predict(x_test[:1])
print("Predicted class index:", np.argmax(pred))
```

Expect modest accuracy (roughly 45–55%). A plain fully connected network ignores image structure. That limitation is exactly why [CNNs](../04-convolutional-neural-networks/README.md) exist.

---
Previous: [Applications](04-applications.md) · Next: [Fundamentals of Image Classification](../02-image-classification/01-fundamentals.md)
