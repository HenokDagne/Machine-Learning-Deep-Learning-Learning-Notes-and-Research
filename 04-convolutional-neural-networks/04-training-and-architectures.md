# 4. Training and Famous Architectures

## 4.1 How a CNN learns

The loop is the same one used in earlier courses, applied to convolution filters.

1. **Forward propagation:** image → conv/ReLU/pool blocks → dense layers → prediction.
2. **Loss:** compare prediction and label, usually with cross-entropy.
3. **Backpropagation:** use the chain rule to find the gradient of the loss for every weight, including every filter value. Gradients flow backward through dense layers, then pooling, then convolutions.
4. **Update:** adjust weights with an optimizer.

The filters start random and become useful detectors because their gradients push them toward patterns that reduce the loss.

## 4.2 Optimizers

| Optimizer | Note |
|---|---|
| Gradient descent / SGD | Basic updates, often with mini-batches |
| SGD with momentum | Smooths updates, speeds up training |
| Adam | Adaptive step sizes, a strong default |

The **learning rate** is usually the most important hyperparameter to tune. See [Optimization](../02-image-classification/05-optimization.md).

## 4.3 The training process

1. Prepare the dataset (resize, normalize, augment).
2. Split into training and validation sets.
3. Choose batch size and number of epochs.
4. Train while watching training and validation loss.
5. Evaluate on a held-out test set.
6. Check generalization; if the gap is large, add regularization such as dropout, weight decay, or data augmentation. See [Course 3](../03-regularization/README.md).

## 4.4 Classic CNN architectures

| Year | Architecture | Key contribution |
|---|---|---|
| 1998 | **LeNet-5** | Early CNN for handwritten digits; conv + pooling + dense pattern |
| 2012 | **AlexNet** | Won ImageNet with GPUs, ReLU, and dropout; launched the deep learning wave |
| 2014 | **VGGNet** | Showed depth with simple stacks of $3\times3$ convolutions |
| 2014 | **GoogLeNet / Inception** | Inception modules run several filter sizes in parallel, efficiently |
| 2015 | **ResNet** | Residual (skip) connections make very deep networks trainable |
| 2017 | **MobileNet** | Depthwise-separable convolutions for phones and embedded devices |
| 2019 | **EfficientNet** | Scales depth, width, and resolution together in a balanced way |

![Classic CNN architectures evolution and ResNet skip connection](../assets/images/cnn-architectures-evolution.png)

```mermaid
flowchart LR
    A1["1998: LeNet-5"] --> A2["2012: AlexNet"]
    A2 --> A3["2014: VGGNet & GoogLeNet"]
    A3 --> A4["2015: ResNet (Skip Connections)"]
    A4 --> A5["2017: MobileNet"]
    A5 --> A6["2019: EfficientNet"]
```

When you study each one, ask three questions: what problem did it solve, what was the main design idea, and what trade-off did it make between accuracy and cost?

---
Previous: [Features and Classification](03-features-and-classification.md) · Next: [Implementation](05-implementation.md)
