# 2. L1 and L2 Regularization

## 2.1 The regularized objective

Regularization adds a penalty for complexity to the original loss:

$$J(W)=L(W)+\lambda R(W)$$

| Symbol | Meaning |
|---|---|
| $J(W)$ | Total objective being minimized |
| $L(W)$ | Original loss (prediction error) |
| $R(W)$ | Regularization penalty |
| $\lambda$ | Regularization strength (a hyperparameter) |
| $W$ | Model weights |

The model now balances two goals: fit the data, and keep the weights simple.

```mermaid
flowchart TD
    OBJ["Total Objective: J(W) = L(W) + lambda * R(W)"] --> L1["L1 (Lasso): sum |w_i| -> Sparse Weights (Feature Selection)"]
    OBJ --> L2["L2 (Ridge): sum w_i^2 -> Small Smooth Weights (Weight Decay)"]
```

## 2.2 The role of lambda

- $\lambda=0$: no penalty, no regularization.
- $\lambda$ too small: overfitting may remain.
- $\lambda$ too large: the model is forced too simple and underfits.
- The best value is chosen using validation data.

## 2.3 L1 regularization (Lasso)

$$J(W)=L(W)+\lambda\sum_{i=1}^{n}|w_i|$$

**Worked example.** Weights $W=[5,-3,2,-4]$:

$$R(W)=|5|+|-3|+|2|+|-4|=14$$

With $\lambda=0.1$, the penalty is $0.1\times14=1.4$.

**Effect: sparsity.** L1 tends to push some weights to exactly zero. For example, weights might move from $[2.5,\,1.8,\,0.9,\,1.2,\,0.5]$ to $[2.2,\,1.5,\,0,\,0,\,0]$. The zeroed weights no longer contribute, so L1 acts as automatic **feature selection**.

Why sparsity helps:

- fewer active connections,
- built-in feature selection,
- models that are often easier to interpret,
- possible savings in storage and compute when sparse operations are supported.

**Gradient.** For a nonzero weight:

$$\frac{\partial R}{\partial w_i}=\lambda\,\mathrm{sign}(w_i)$$

so

$$\frac{\partial J}{\partial w_i}=\frac{\partial L}{\partial w_i}+\lambda\,\mathrm{sign}(w_i)$$

At exactly zero the absolute value is not differentiable, so a subgradient is used.

> **Important:** the tendency to produce exact zeros comes from the nonsmooth penalty. Plain gradient descent does not reliably land on exact zeros by itself. Proximal methods (soft thresholding) are commonly used for that.

**Use L1 when** you have many features, expect many to be irrelevant, and want a sparse or interpretable model.

## 2.4 L2 regularization (Ridge)

$$J(W)=L(W)+\lambda\sum_{i=1}^{n}w_i^2$$

**Worked example.** Same weights $W=[5,-3,2,-4]$:

$$R(W)=25+9+4+16=54$$

With $\lambda=0.1$, the penalty is $0.1\times54=5.4$.

**Effect: weight shrinkage.** L2 makes weights smaller but generally not exactly zero. For example $[5,-3,2,-4]$ might shrink to $[2.5,-1.5,1,-2]$.

**Gradient.**

$$\frac{\partial R}{\partial w_i}=2\lambda w_i$$

$$\frac{\partial J}{\partial w_i}=\frac{\partial L}{\partial w_i}+2\lambda w_i$$

The penalty gradient grows with the weight's size, so large weights get pulled toward zero harder than small ones.

**Use L2 when** most features are useful and you want a general-purpose way to keep weights small and smooth.

## 2.5 Weight decay

With plain gradient descent on the L2 objective:

$$w_{t+1}=w_t-\alpha\left(\frac{\partial L}{\partial w_t}+2\lambda w_t\right)$$

Rearranged:

$$w_{t+1}=(1-2\alpha\lambda)\,w_t-\alpha\frac{\partial L}{\partial w_t}$$

Each step first multiplies the weight by a factor slightly below 1 (the "decay"), then applies the usual loss-gradient update.

> Libraries define weight decay with different scaling conventions. With adaptive optimizers such as Adam, adding an L2 penalty to the loss is **not** the same as decoupled weight decay (AdamW).

## 2.6 L1 vs. L2 side by side

Using $W=[5,-3,2,-4]$ and $\lambda=0.1$:

| | L1 | L2 |
|---|---|---|
| Formula | $\sum\lvert w_i\rvert$ | $\sum w_i^2$ |
| Per-weight contributions | 5, 3, 2, 4 | 25, 9, 4, 16 |
| Total | 14 | 54 |
| Penalty at $\lambda=0.1$ | 1.4 | 5.4 |

The two penalties live on different scales, so a $\lambda$ that works for one will not necessarily work for the other.

| Property | L1 | L2 |
|---|---|---|
| Penalty | Absolute value | Squared value |
| Main effect | Sparsity | Shrinkage |
| Exact zero weights | Encouraged | Generally not |
| Feature selection | Yes | Not directly |
| Gradient | $\lambda\,\mathrm{sign}(w)$ | $2\lambda w$ |
| Common name | Lasso | Ridge |

### Geometric intuition

In two dimensions, the L1 constraint region is a **diamond** and the L2 region is a **circle**. The diamond's corners sit on the axes, so the optimum often lands where one weight is exactly zero. The circle's smooth edge gives small but nonzero weights.

![Geometric comparison of L1 diamond vs L2 circle regularization](../assets/images/l1-vs-l2-geometry.jpg)

---
Previous: [Overfitting and Generalization](01-overfitting-and-generalization.md) · Next: [Regularization in Neural Networks](03-regularization-in-neural-networks.md)
