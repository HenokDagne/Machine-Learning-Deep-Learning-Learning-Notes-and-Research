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

## 5.6 First-order vs. second-order optimization

Optimization algorithms are grouped by the highest derivative they use to update parameters:

- **First-order optimization** uses only **first derivatives** (the gradient $\nabla f(w)$). It knows *which way is downhill*, not *how curved the valley is*.
- **Second-order optimization** uses both **first and second derivatives** (the gradient $\nabla f(w)$ and the **Hessian matrix** $H = \nabla^2 f(w)$). It measures local curvature, fits a quadratic bowl, and jumps toward the bottom of that bowl.

![First-order vs. second-order optimization in 1D and 2D](../assets/images/first-vs-second-order-optimization.png)

![3D loss surface and multiple optimization vectors comparing first-order and second-order steps](../assets/images/first-vs-second-order-3d-vectors.png)

```mermaid
flowchart LR
    W["Current Weights w_t"] --> G["1st Derivative: Gradient g = ∇f(w_t)"]
    G -->|"First-Order (GD, SGD, Adam)"| U1["Step: w_t - lr * g (Slope only)"]
    G --> H["2nd Derivative: Hessian H = ∇²f(w_t)"]
    H -->|"Second-Order (Newton's Method)"| U2["Step: w_t - H⁻¹ g (Slope + Curvature)"]
```

### Mathematical formulation (Taylor expansion)

Consider taking a small step $\Delta w$ from the current point $w$.

**1. First-order optimization (linear approximation):**

Keep only the linear term of the Taylor series:

$$f(w + \Delta w) \approx f(w) + \nabla f(w)^T \Delta w$$

To decrease $f$ locally, step in the steepest descent direction $-\nabla f(w)$ with a chosen step size (learning rate) $\alpha$:

$$w_{t+1} = w_t - \alpha \nabla f(w_t)$$

Because a linear approximation has no minimum of its own, you **must** pick $\alpha$ carefully. In narrow, steep valleys, gradient descent zig-zags across the steep walls.

**2. Second-order optimization (quadratic approximation & Newton's method):**

Keep up to the quadratic curvature term of the Taylor series:

$$f(w + \Delta w) \approx f(w) + \nabla f(w)^T \Delta w + \frac{1}{2}\Delta w^T H \Delta w$$

where $H = \nabla^2 f(w) \in \mathbb{R}^{n \times n}$ is the **Hessian matrix** of second partial derivatives:

$$H_{ij} = \frac{\partial^2 f}{\partial w_i \partial w_j}$$

Assuming $H$ is positive definite (locally bowl-shaped), find the step $\Delta w$ that minimizes this quadratic bowl by setting its derivative with respect to $\Delta w$ to zero:

$$\nabla f(w) + H\,\Delta w = 0 \implies \Delta w = -H^{-1}\nabla f(w)$$

This gives **Newton's update rule**:

$$w_{t+1} = w_t - H^{-1}\nabla f(w_t)$$

Notice that $H^{-1}$ automatically rescales each direction by its curvature: large steps along flat directions, small steps along steep directions—and **no manual learning rate $\alpha$** is needed near the minimum.

### Worked example by hand

Minimize $f(w) = \frac{1}{4}w^4 - w + 2$ (true minimum at $w^* = 1$) starting from $w_0 = 2$:

- First derivative: $f'(w) = w^3 - 1 \implies f'(2) = 7$
- Second derivative: $f''(w) = 3w^2 \implies f''(2) = 12$

| Step | First-order (GD, $\alpha = 0.1$) | Second-order (Newton: $w - f'(w)/f''(w)$) |
|---|---|---|
| $t=0$ | $w_0 = 2.000$ | $w_0 = 2.000$ |
| $t=1$ | $2.0 - 0.1(7) = 1.300$ | $2.0 - 7/12 = 1.417$ |
| $t=2$ | $1.3 - 0.1(1.197) = 1.180$ | $1.417 - 1.845/6.024 = 1.111$ |
| $t=3$ | $1.180 - 0.1(0.643) = 1.116$ | $1.111 - 0.371/3.703 = 1.011$ |
| $t=4$ | $1.116 - 0.1(0.390) = 1.077$ | $1.011 - 0.033/3.066 = 1.0001$ |

Newton's method achieves **quadratic convergence** (the number of accurate digits roughly doubles each step), whereas gradient descent converges linearly.

### Why deep learning mostly uses first-order methods

| Property | First-Order (SGD, Adam) | Second-Order (Newton) | Quasi-Newton (L-BFGS) |
|---|---|---|---|
| Information used | Gradient $\nabla f$ | Gradient $\nabla f$ + Hessian $H$ | Gradient history $\approx H^{-1}$ |
| Memory per step | $O(n)$ | $O(n^2)$ | $O(m \cdot n)$ |
| Compute per step | $O(n)$ | $O(n^3)$ to invert $H$ | $O(m \cdot n)$ |
| Convergence rate | Linear (needs tuning $\alpha$) | Quadratic near minimum | Superlinear |
| Deep learning use | Standard for large models | Impractical for millions of weights | Useful for small/medium deterministic problems |

For a neural network with $n = 10^8$ parameters, storing the $n \times n$ Hessian requires $10^{16}$ numbers (~40 exabytes), making exact Newton's method infeasible. Adaptive first-order optimizers like **Adam** and **RMSProp** bridge the gap cheaply by estimating only the *diagonal* curvature in $O(n)$ memory.

### Python comparison: Gradient Descent vs. Newton's Method

Compare both methods on the ill-conditioned 2D valley $f(w_1, w_2) = \frac{1}{2}(w_1^2 + 10w_2^2)$:

```python
import numpy as np

def grad(w):
    return np.array([w[0], 10.0 * w[1]])

def hessian(_w):
    return np.array([[1.0, 0.0],
                     [0.0, 10.0]])

# 1. First-order: Gradient Descent (15 steps)
w_gd = np.array([-3.6, 1.2])
for _ in range(15):
    w_gd = w_gd - 0.16 * grad(w_gd)

# 2. Second-order: Newton's Method (1 step!)
w_newton = np.array([-3.6, 1.2])
w_newton = w_newton - np.linalg.solve(hessian(w_newton), grad(w_newton))

print("After 15 GD steps:    ", np.round(w_gd, 4))      # [-0.2633 -0.0006]
print("After 1 Newton step:  ", np.round(w_newton, 4))  # [0. 0.]
```

---
Previous: [Softmax and Loss](04-softmax-and-loss.md) · Next: [Implementation and Project](06-implementation-and-project.md)
