# 6. Implementation, Project, and the Road to Neural Networks

## 6.1 Tools

| Tool             | Used for                                |
| ---------------- | --------------------------------------- |
| Python           | Main language                           |
| NumPy            | Matrix math and from-scratch algorithms |
| Matplotlib       | Plotting images and loss curves         |
| PyTorch          | Building and training neural networks   |
| Jupyter Notebook | Interactive experiments                 |

## 6.2 Implementation sequence

| No. | Implement                       | With              |
| --- | ------------------------------- | ----------------- |
| 1   | Image loading and visualization | NumPy, Matplotlib |
| 2   | L1 and L2 distance              | NumPy             |
| 3   | KNN                             | NumPy             |
| 4   | Cross-validation                | NumPy             |
| 5   | Linear classifier               | NumPy             |
| 6   | Softmax                         | NumPy             |
| 7   | Cross-entropy                   | NumPy             |
| 8   | Gradient descent                | NumPy             |
| 9   | Training pipeline               | PyTorch           |

## 6.3 Dataset: CIFAR-10

- 60,000 color images, $32\times32$ pixels
- 10 classes
- 50,000 training images and 10,000 test images

Small enough to run on a laptop, rich enough to show the limits of KNN and linear models. Download: <https://www.cs.toronto.edu/~kriz/cifar.html>

## 6.4 Final project: an image classification system

| Phase | Task                                  |
| ----- | ------------------------------------- |
| 1     | Download and explore CIFAR-10         |
| 2     | Preprocess images                     |
| 3     | Implement KNN                         |
| 4     | Compare L1 and L2 distances           |
| 5     | Tune K using validation data          |
| 6     | Implement a linear classifier         |
| 7     | Implement Softmax and cross-entropy   |
| 8     | Train with gradient descent           |
| 9     | Evaluate model performance            |
| 10    | Compare KNN and the linear classifier |

**Deliverables:** Python source code, Jupyter notebooks, short mathematical explanations, training and evaluation results, an accuracy comparison, loss plots, and a short write-up.

Expect both KNN and a linear classifier to land at roughly 30–40% accuracy on raw CIFAR-10 pixels. Both are far from what CNNs achieve, which is the point of the comparison.

## 6. From linear classifiers to neural networks

A single linear transformation can only draw straight boundaries. Real images are far more complicated. Neural networks add two things:

- **Hidden layers** that build intermediate representations.
- **Nonlinear activations** (ReLU, sigmoid, tanh) between layers.

![Linear classifier vs. nonlinear neural network decision boundary](../assets/images/linear-to-mlp-bridge.png)

```mermaid
flowchart LR
    subgraph Linear["Linear Classifier"]
        LX["Input x"] --> LW["Wx + b"] --> LS["Scores"]
    end
    subgraph MLP["2-Layer Neural Network"]
        NX["Input x"] --> NH1["W1x + b1"] --> NR["ReLU"] --> NH2["W2h + b2"] --> NS["Scores"]
    end
```

Topics to study next: the perceptron, artificial neurons, activation functions, hidden layers, multilayer perceptrons (MLPs), forward propagation, and backpropagation.

For images specifically, the next step is the CNN: convolution, filters, feature maps, stride, padding, pooling, and fully connected layers. That is the subject of [Course 4](../04-convolutional-neural-networks/README.md). First, read [Course 3 on regularization](../03-regularization/README.md), because every real training run has to deal with overfitting.

---
Previous: [Optimization](05-optimization.md) · Next: [Overfitting and Generalization](../03-regularization/01-overfitting-and-generalization.md)
