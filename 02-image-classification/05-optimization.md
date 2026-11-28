# 5. Optimization and Gradient Descent

Training means finding parameters $W$ and $b$ that make the loss small.

## 5.1 Core ideas

- **Objective function:** the quantity we minimize (the loss, possibly plus a penalty).
- **Gradient:** the vector of partial derivatives. It points in the direction the loss increases fastest.
- **Chain rule:** the tool that lets us compute gradients through composed functions.

## 5.2 Gradient descent

Move the parameters a small step in the opposite direction of the gradient:

$$W_{t+1}=W_t-\alpha\,\nabla_W L$$

$\alpha$ is the **learning rate**.

- Too large: the loss bounces around or blows up.
- Too small: training is painfully slow.
- Just right: the loss falls smoothly and settles.

![Gradient descent on a loss landscape and learning rate comparison](../assets/images/gradient-descent-landscape.jpg)

One **iteration** is one update. One **epoch** is one pass through the whole training set.

## 5.3 Variants

| Method | What it does |
|---|---|
| Batch gradient descent | Uses all training data per step. Accurate but slow |
| Stochastic gradient descent (SGD) | One example per step. Fast but noisy |
| Mini-batch gradient descent | A small batch per step. The practical standard |
| Momentum | Keeps a running average of past gradients to smooth and speed up progress |
| RMSProp | Scales each parameter's step by recent gradient size |
| Adam | Combines momentum and RMSProp-style scaling, a common default |

## 5.4 Backpropagation

Backpropagation computes all gradients efficiently:

1. **Forward pass:** compute the output and loss, storing intermediate values in a computational graph.
2. **Backward pass:** walk the graph in reverse, applying the chain rule at each node.
3. **Update:** use the gradients to adjust weights.

```mermaid
flowchart LR
    X["Input x, Weights W"] -->|"Forward Pass"| S["Scores s = Wx + b"]
    S -->|"Forward Pass"| L["Softmax + Loss L"]
    L -->|"Backward Pass: dL/ds"| DS["Score Gradients"]
    DS -->|"Backward Pass: Chain Rule"| DW["Weight Gradients dW, db"]
    DW -->|"Update: W - lr * dW"| X
```

For Softmax with cross-entropy, the gradient with respect to the scores has a simple form: the predicted probabilities, with 1 subtracted at the correct class, divided by the batch size.

## 5.5 Training a linear classifier

```python
import numpy as np

def softmax(scores):
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)

def loss_and_grads(W, b, X, y, reg=0.0):
    """W: (C, D), b: (C,), X: (N, D), y: (N,) integer labels."""
    N = X.shape[0]
    probs = softmax(X @ W.T + b)
    loss = -np.log(probs[np.arange(N), y]).mean() + reg * np.sum(W ** 2)

    dscores = probs.copy()
    dscores[np.arange(N), y] -= 1
    dscores /= N
    dW = dscores.T @ X + 2 * reg * W
    db = dscores.sum(axis=0)
    return loss, dW, db

def train(X, y, num_classes, lr=1e-3, epochs=100, batch_size=256, reg=1e-4):
    N, D = X.shape
    W = 0.001 * np.random.randn(num_classes, D)
    b = np.zeros(num_classes)
    history = []
    for epoch in range(epochs):
        order = np.random.permutation(N)
        for start in range(0, N, batch_size):
            idx = order[start:start + batch_size]
            loss, dW, db = loss_and_grads(W, b, X[idx], y[idx], reg)
            W -= lr * dW
            b -= lr * db
        history.append(loss)
    return W, b, history
```

Plot `history` to watch the loss fall. A flat or rising curve usually means the learning rate needs adjusting.

The `reg` term is L2 regularization, covered in [Course 3](../03-regularization/README.md).

---
Previous: [Softmax and Loss](04-softmax-and-loss.md) · Next: [Implementation and Project](06-implementation-and-project.md)
