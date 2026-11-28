# Deep Learning Research Notes

A structured set of study notes that takes you from the basic ideas of deep learning to image classification, regularization, and convolutional neural networks (CNNs). The notes are written to be read in order, with the math worked out by hand and the code kept small enough to run and modify.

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

## Learning path

| Step | Course | What you get |
|---|---|---|
| 1 | [Modern Deep Learning](01-modern-deep-learning/README.md) | The big picture: history, why deep learning works now, core math, applications, and risks |
| 2 | [Image Classification](02-image-classification/README.md) | KNN, linear classifiers, Softmax, cross-entropy, and gradient descent, implemented from scratch |
| 3 | [Regularization](03-regularization/README.md) | Why models overfit and how L1, L2, and Elastic Net control it |
| 4 | [Convolutional Neural Networks](04-convolutional-neural-networks/README.md) | Convolution, pooling, feature hierarchies, training, and classic architectures |
| 5 | [Generative Adversarial Networks](05-generative-adversarial-networks/README.md) | Generator vs. Discriminator, minimax game, mode collapse, DCGAN/CycleGAN/StyleGAN, and PyTorch code |

Do not jump straight to CNNs. Courses 2 and 3 supply the loss functions, gradients, and generalization ideas that CNN training depends on.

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
