# 3. Linear Classifiers

## 3.1 From memorizing to learning

KNN keeps the whole dataset. A linear classifier instead compresses what it learned into a small set of **parameters** (weights and biases), so prediction is fast and the data can be discarded after training.

## 3.2 The model

$$f(x,W,b)=Wx+b$$

Let $D$ be the number of input features and $C$ the number of classes.

$$x\in\mathbb{R}^{D},\quad W\in\mathbb{R}^{C\times D},\quad b\in\mathbb{R}^{C},\quad s=Wx+b\in\mathbb{R}^{C}$$

- Each row of $W$ is a template for one class.
- The output $s$ holds one **score** per class.
- The predicted class is the one with the highest score.

For CIFAR-10, $D=3072$ and $C=10$, so $W$ is $10\times3072$ and $b$ has 10 entries: 30,730 parameters in total.

## 3.3 Three ways to read it

1. **Algebraic:** a matrix multiplication plus a bias.
2. **Visual:** each row of $W$, reshaped to image size, is a class template. Scores measure how well the image matches each template.
3. **Geometric:** each class score defines a hyperplane in pixel space, and the decision boundaries between classes are linear.

![Linear classifier template matching and linear decision boundaries](../assets/images/linear-classifier-templates.jpg)

## 3.4 Decision boundaries

- A linear classifier splits the space with straight lines (planes, hyperplanes in higher dimensions).
- It works well when classes are **linearly separable** and fails when they are not.
- It handles multiple classes by scoring each one and choosing the largest.

## 3.5 Limitations

- One linear transformation cannot capture complex, nonlinear relationships.
- A template per class cannot represent many variations of that class (a horse facing left and right).
- It cannot model interactions between features.

Neural networks fix this by stacking layers with nonlinear activations. See [the bridge to neural networks](06-implementation-and-project.md#6-from-linear-classifiers-to-neural-networks).

## Practice

Compute class scores with NumPy for a tiny dataset:

```python
import numpy as np

x = np.array([1.0, 2.0, -1.0])        # D = 3
W = np.array([[0.2, -0.5, 0.1],
              [1.5,  1.3, 2.1],
              [0.0,  0.25, 0.2]])      # C = 3
b = np.array([1.1, 3.2, -1.2])

scores = W @ x + b
print(scores, "-> predicted class:", scores.argmax())
```

---
Previous: [K-Nearest Neighbors](02-knn.md) · Next: [Softmax and Loss](04-softmax-and-loss.md)
