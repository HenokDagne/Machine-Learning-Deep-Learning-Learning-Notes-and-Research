# 3. Regularization in Neural Networks

## 3.1 Where the penalty is applied

A small network:

$$h=f(W_1x+b_1),\qquad \hat y=g(W_2h+b_2)$$

Regularization is normally applied to the **weights** $W_1,W_2$, not necessarily to the biases. With L2:

$$J=L(W_1,W_2)+\lambda\left(\lVert W_1\rVert_2^2+\lVert W_2\rVert_2^2\right)$$

## 3.2 Why it matters in deep learning

Deep networks (CNNs, RNNs, Transformers) can have millions of parameters, enough to memorize the training set. Regularization limits that tendency and improves generalization.

## 3.3 Elastic Net

Elastic Net combines both penalties:

$$J(W)=L(W)+\lambda_1\sum_i|w_i|+\lambda_2\sum_i w_i^2$$

- The L1 part encourages sparse weights.
- The L2 part keeps the remaining weights small.

It is useful when you want feature selection and controlled weight size at the same time.

## 3.4 Other regularization techniques

| Technique | Main idea |
|---|---|
| L1 | Penalize absolute weights |
| L2 | Penalize squared weights |
| Elastic Net | Combine L1 and L2 |
| Dropout | Randomly switch off neurons during training |
| Data augmentation | Increase variety in the training data |
| Early stopping | Stop when validation performance starts to get worse |

![Where regularization acts in a neural network and lambda tuning curve](../assets/images/nn-regularization-map.png)

```mermaid
flowchart TD
    IN["Training Data"] -->|"Data Augmentation"| NET["Neural Network"]
    NET -->|"L1 / L2 / Elastic Net"| W["Weights (Penalized)"]
    NET -->|"Dropout"| H["Hidden Units (Randomly Masked)"]
    NET -->|"Monitor Val Loss"| ES["Early Stopping"]
```

## 3.5 Do not confuse these

| Technique | Purpose |
|---|---|
| Gradient descent | Updates parameters |
| Momentum | Smooths updates |
| Learning rate | Controls step size |
| L1 | Encourages sparse weights |
| L2 | Discourages large weights |
| Dropout | Randomly disables units during training |
| Batch normalization | Normalizes intermediate activations |

They often work together but solve different problems.

## 3.6 Tuning lambda

Do not guess $\lambda$. Try a range of values on a log scale and compare validation performance:

$$\lambda\in\{0.0001,\,0.001,\,0.01,\,0.1,\,1\}$$

Train a model for each, then pick the value with the lowest validation error that does not show a large training/validation gap.

## 3.7 Common mistakes

1. Assuming a larger $\lambda$ always helps.
2. Regularizing without watching validation loss.
3. Confusing L2 regularization with dropout.
4. Expecting L2 to produce exact zeros.
5. Comparing L1 and L2 penalty values without accounting for their different scales.
6. Forgetting to tune $\lambda$ on validation data.

---
Previous: [L1 and L2](02-l1-and-l2.md) · Next: [Implementation and Revision](04-implementation-and-revision.md)
