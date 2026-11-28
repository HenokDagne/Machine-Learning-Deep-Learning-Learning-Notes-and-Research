# Deep Learning Research Notes

A structured set of study notes that takes you from the basic ideas of deep learning to image classification, regularization, convolutional neural networks (CNNs), and generative adversarial networks (GANs). The notes are written to be read in order like a textbook, with the math worked out by hand, visual diagrams, and small runnable code examples.

They follow the Stanford CS231n style of teaching: understand the idea, work the formula, then implement it.

## Repository structure

```
deep-learning-research-notes/
├── README.md
├── assets/
│   └── images/
├── 01-modern-deep-learning/
│   ├── README.md
│   ├── 01-introduction.md
│   ├── 02-modern-era.md
│   ├── 03-math-foundations.md
│   ├── 04-applications.md
│   └── 05-challenges-and-practice.md
├── 02-image-classification/
│   ├── README.md
│   ├── 01-fundamentals.md
│   ├── 02-knn.md
│   ├── 03-linear-classifiers.md
│   ├── 04-softmax-and-loss.md
│   ├── 05-optimization.md
│   └── 06-implementation-and-project.md
├── 03-regularization/
│   ├── README.md
│   ├── 01-overfitting-and-generalization.md
│   ├── 02-l1-and-l2.md
│   ├── 03-regularization-in-neural-networks.md
│   └── 04-implementation-and-revision.md
└── 04-convolutional-neural-networks/
    ├── README.md
    ├── 01-foundations-and-architecture.md
    ├── 02-convolution-and-pooling.md
    ├── 03-features-and-classification.md
    ├── 04-training-and-architectures.md
    └── 05-implementation.md
└── 05-generative-adversarial-networks/
    ├── README.md
    ├── 01-gan-fundamentals.md
    ├── 02-math-and-training.md
    └── 03-variants-and-implementation.md
```

## Table of Contents

### [Course 1: The Modern Era of Deep Learning](01-modern-deep-learning/README.md)
*The big picture: history, why deep learning works now, core math, applications, and risks.*

| Section | Title                                                                            | Key Topics                                                                                          |
| ------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| 1.1     | [Introduction to Deep Learning](01-modern-deep-learning/01-introduction.md)      | AI vs. ML vs. DL, neurons, weights, learning loop                                                   |
| 1.2     | [The Modern Era](01-modern-deep-learning/02-modern-era.md)                       | History (1943–2012), GPU compute, ImageNet, AlexNet                                                 |
| 1.3     | [Mathematical Foundations](01-modern-deep-learning/03-math-foundations.md)       | Neuron equation, activations, cross-entropy, backpropagation                                        |
| 1.4     | [Applications](01-modern-deep-learning/04-applications.md)                       | Classification, object detection, segmentation, generative AI                                       |
| 1.5     | [Challenges and Practice](01-modern-deep-learning/05-challenges-and-practice.md) | Bias, privacy, interpretability, first TensorFlow CIFAR-10 lab                                      |

### [Course 2: Image Classification](02-image-classification/README.md)
*KNN, linear classifiers, Softmax, cross-entropy, first- and second-order optimization, implemented from scratch.*

| Section | Title                                                                                  | Key Topics                                                                  |
| ------- | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| 2.1     | [Fundamentals of Image Classification](02-image-classification/01-fundamentals.md)     | RGB tensors, challenges, train/val/test splits, precision & recall          |
| 2.2     | [K-Nearest Neighbors (KNN)](02-image-classification/02-knn.md)                         | L1 & L2 distances, NumPy KNN, K-fold cross-validation                       |
| 2.3     | [Linear Classifiers](02-image-classification/03-linear-classifiers.md)                 | $f(x, W, b) = Wx + b$, algebraic/visual/geometric views                     |
| 2.4     | [Softmax and Cross-Entropy Loss](02-image-classification/04-softmax-and-loss.md)       | Logits to probabilities, numerical stability, cross-entropy                 |
| 2.5     | [Optimization and Gradient Descent](02-image-classification/05-optimization.md)        | SGD, Momentum, Adam, 1st-order vs. 2nd-order (Newton's method & 3D vectors) |
| 2.6     | [Implementation and Project](02-image-classification/06-implementation-and-project.md) | CIFAR-10 project plan, bridge from linear models to MLPs                    |

### [Course 3: Regularization](03-regularization/README.md)
*Why models overfit and how L1, L2, Elastic Net, and neural-network regularization control it.*

| Section | Title                                                                                          | Key Topics                                                                 |
| ------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| 3.1     | [Overfitting and Generalization](03-regularization/01-overfitting-and-generalization.md)       | Loss functions, underfitting vs. overfitting, bias–variance tradeoff       |
| 3.2     | [L1 and L2 Regularization](03-regularization/02-l1-and-l2.md)                                  | Lasso sparsity, Ridge weight decay, $\lambda$, diamond vs. circle geometry |
| 3.3     | [Regularization in Neural Networks](03-regularization/03-regularization-in-neural-networks.md) | Elastic Net, Dropout, BatchNorm, Data Augmentation, tuning $\lambda$       |
| 3.4     | [Implementation and Revision](03-regularization/04-implementation-and-revision.md)             | NumPy & PyTorch examples, 10-question quiz, formula sheet                  |

### [Course 4: Convolutional Neural Networks (CNNs)](04-convolutional-neural-networks/README.md)
*Convolution, pooling, feature hierarchies, training, and classic vision architectures.*

| Section | Title                                                                                                  | Key Topics                                                        |
| ------- | ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------- |
| 4.1     | [Foundations and Architecture](04-convolutional-neural-networks/01-foundations-and-architecture.md)    | Local connectivity, parameter sharing, end-to-end CNN flow        |
| 4.2     | [Convolution, Activation, and Pooling](04-convolutional-neural-networks/02-convolution-and-pooling.md) | Kernels, stride, padding, output size formula, ReLU, max pooling  |
| 4.3     | [Features and Classification](04-convolutional-neural-networks/03-features-and-classification.md)      | Feature hierarchy, receptive fields, flattening, dense layers     |
| 4.4     | [Training and Famous Architectures](04-convolutional-neural-networks/04-training-and-architectures.md) | LeNet-5, AlexNet, VGG, GoogLeNet, ResNet, MobileNet, EfficientNet |
| 4.5     | [Practical CNN Implementation](04-convolutional-neural-networks/05-implementation.md)                  | Cats-vs.-dogs classifier in TensorFlow/Keras, project structure   |

### [Course 5: Generative Adversarial Networks (GANs)](05-generative-adversarial-networks/README.md)
*Generator vs. Discriminator, minimax game, mode collapse, modern GAN variants, and PyTorch code.*

| Section | Title                                                                                               | Key Topics                                                                        |
| ------- | --------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| 5.1     | [GAN Fundamentals](05-generative-adversarial-networks/01-gan-fundamentals.md)                       | Discriminative vs. generative, counterfeiter analogy, $G(z)$ & $D(x)$             |
| 5.2     | [Math and Training Dynamics](05-generative-adversarial-networks/02-math-and-training.md)            | Minimax objective $V(D, G)$, Nash equilibrium, mode collapse, vanishing gradients |
| 5.3     | [Variants and Implementation](05-generative-adversarial-networks/03-variants-and-implementation.md) | DCGAN, cGAN, WGAN-GP, CycleGAN, StyleGAN, FID, PyTorch MNIST GAN                  |

> **Recommended reading order:** Start at [Course 1](01-modern-deep-learning/README.md) and follow the `Next:` links at the bottom of each page. Courses 2 and 3 supply the loss functions, gradients, and regularization ideas that CNNs and GANs depend on.

## How to study each concept

1. **Understand** the definition and the intuition.
2. **Calculate** a small example by hand.
3. **Visualize** what the algorithm is doing.
4. **Implement** it in Python.
5. **Experiment** by changing parameters and watching the results.
6. **Write down** what you learned in your own words.

## Notes on formatting

- Math uses LaTeX (`$...$` and `$$...$$`), which GitHub renders automatically.
- Diagrams use [Mermaid](https://mermaid.js.org/) fenced code blocks (` ```mermaid `), and visual illustrations live in [`assets/images/`](assets/images/).
- Each file ends with a link to the next one.
- Code examples use NumPy for algorithms built from scratch, and PyTorch or TensorFlow/Keras for training pipelines.

## References

- Stanford CS231n: <https://cs231n.stanford.edu/>
- Dive into Deep Learning: <https://d2l.ai/>
- PyTorch tutorials: <https://pytorch.org/tutorials/>
- CIFAR-10 dataset: <https://www.cs.toronto.edu/~kriz/cifar.html>

---
Start reading: [Course 1: Modern Deep Learning](01-modern-deep-learning/README.md) · [Page 1.1: Introduction](01-modern-deep-learning/01-introduction.md)
