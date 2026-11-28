# Course 2: Image Classification, From KNN to Linear Classifiers and Softmax

**Goal:** learn how a computer classifies images, starting with the simplest method (nearest neighbors) and building up to linear classifiers, Softmax, cross-entropy, and gradient descent. Every idea is implemented from scratch so nothing is a black box.

## Learning outcomes

By the end you should be able to:

- explain how images are represented and why classifying them is hard,
- implement K-Nearest Neighbors with NumPy,
- choose hyperparameters with a validation set and cross-validation,
- compute class scores with $Wx+b$,
- explain and implement Softmax and cross-entropy loss,
- train a linear classifier with gradient descent,
- explain why we need neural networks and CNNs.

## Contents

| #   | Note                                                           | Topics                                                                          |
| --- | -------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| 1   | [Fundamentals](01-fundamentals.md)                             | Image representation, challenges, data-driven learning, dataset splits, metrics |
| 2   | [K-Nearest Neighbors](02-knn.md)                               | Distances, algorithm, choosing K, cross-validation                              |
| 3   | [Linear Classifiers](03-linear-classifiers.md)                 | $f(x,W,b)=Wx+b$, interpretations, decision boundaries                           |
| 4   | [Softmax and Loss](04-softmax-and-loss.md)                     | Probabilities and cross-entropy                                                 |
| 5   | [Optimization](05-optimization.md)                             | Gradient descent, SGD variants, backpropagation                                 |
| 6   | [Implementation and Project](06-implementation-and-project.md) | Tools, CIFAR-10, final project, bridge to neural networks                       |

## Suggested six-week schedule

| Week | Focus                                     | Outcome                         |
| ---- | ----------------------------------------- | ------------------------------- |
| 1    | Fundamentals and the data-driven approach | Understand image representation |
| 2    | KNN and distance functions                | Implement KNN                   |
| 3    | Evaluation and cross-validation           | Tune KNN properly               |
| 4    | Linear classifiers and Softmax            | Implement a linear classifier   |
| 5    | Cross-entropy and optimization            | Train the classifier            |
| 6    | Project and neural network introduction   | Finish the CIFAR-10 experiments |

---
Previous: [Challenges and Practice](../01-modern-deep-learning/05-challenges-and-practice.md) · Next: [Fundamentals](01-fundamentals.md)
