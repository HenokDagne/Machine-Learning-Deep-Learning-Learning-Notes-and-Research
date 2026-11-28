# 1. Foundations and Architecture

## 1.1 What is a CNN?

A **convolutional neural network** is a neural network designed for grid-like data, especially images. Instead of connecting every input to every neuron, it slides small learnable filters across the image to detect patterns such as edges, textures, and shapes.

CNNs are used for image classification, object detection, segmentation, medical imaging, and many other vision tasks.

## 1.2 How computers represent images

- An image is a numerical array.
- **Grayscale:** one channel, shape $H\times W$.
- **RGB:** three channels, shape $H\times W\times 3$.
- Pixel values are usually 0–255 and are normalized (for example divided by 255) before training.

## 1.3 Why not just use a regular neural network?

A fully connected network on a $224\times224$ RGB image has $224\times224\times3=150{,}528$ inputs. A first layer of just 1,000 neurons would need over **150 million** weights. Problems:

- **Too many parameters:** slow, memory-hungry, and prone to overfitting.
- **Ignores spatial structure:** flattening throws away which pixels are neighbors.

CNNs fix this with two ideas:

- **Local connectivity:** each neuron looks only at a small patch.
- **Parameter sharing:** the same filter is reused at every position, so a pattern learned in one place is detected everywhere.

A $3\times3$ filter over 3 channels has only 27 weights plus a bias, no matter how large the image is.

## 1.4 The overall workflow

![End-to-end CNN architecture flow](../assets/images/cnn-architecture-flow.png)

```mermaid
flowchart LR
    IN["Input Image (H x W x C)"] --> CONV["Convolution (Filters)"]
    CONV --> RELU["ReLU (Nonlinearity)"]
    RELU --> POOL["Pooling (Downsample)"]
    POOL -->|"Repeat N times"| CONV
    POOL --> FLAT["Flatten"]
    FLAT --> FC["Fully Connected"]
    FC --> OUT["Output Probabilities"]
```

## 1.5 Main components

| Layer                   | Role                                          |
| ----------------------- | --------------------------------------------- |
| Input                   | Holds the image                               |
| Convolution             | Detects local patterns with learnable filters |
| Activation              | Adds nonlinearity (usually ReLU)              |
| Pooling                 | Reduces spatial dimensions                    |
| Flatten                 | Reshapes feature maps into a vector           |
| Fully connected (dense) | Combines features for classification          |
| Output                  | Gives class scores or probabilities           |

---
Previous: [Implementation and Revision](../03-regularization/04-implementation-and-revision.md) · Next: [Convolution and Pooling](02-convolution-and-pooling.md)
