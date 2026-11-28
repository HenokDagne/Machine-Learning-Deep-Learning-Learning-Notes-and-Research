# 4. Implementation, Quiz, and Revision

## 4.1 Calculate L1 and L2 penalties

```python
import numpy as np

weights = np.array([5, -3, 2, -4])
lambda_value = 0.1

l1_penalty = lambda_value * np.sum(np.abs(weights))
l2_penalty = lambda_value * np.sum(weights ** 2)

print("Weights:", weights)
print("L1 penalty:", l1_penalty)
print("L2 penalty:", l2_penalty)
```

Expected output:

```
Weights: [ 5 -3  2 -4]
L1 penalty: 1.4000000000000001
L2 penalty: 5.4
```

(The L1 value shows floating-point rounding; it equals 1.4.)

## 4.2 A regularized loss function

```python
import numpy as np

def regularized_loss(original_loss, weights, lambda_value, method="l2"):
    if method == "l1":
        penalty = np.sum(np.abs(weights))
    elif method == "l2":
        penalty = np.sum(weights ** 2)
    else:
        raise ValueError("method must be 'l1' or 'l2'")
    return original_loss + lambda_value * penalty

weights = np.array([2.0, -3.0, 1.0])
print("L1:", regularized_loss(0.5, weights, 0.1, "l1"))   # 0.5 + 0.1*6  = 1.1
print("L2:", regularized_loss(0.5, weights, 0.1, "l2"))   # 0.5 + 0.1*14 = 1.9
```

## 4.3 Regularization in PyTorch

**L2 through weight decay:**

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 2)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-3)

inputs = torch.randn(8, 10)
labels = torch.randint(0, 2, (8,))

optimizer.zero_grad()
loss = criterion(model(inputs), labels)
loss.backward()
optimizer.step()
```

With plain SGD, `weight_decay` has an L2-style effect.

**L1 added manually to the loss:**

```python
l1_lambda = 1e-4
l1_penalty = sum(p.abs().sum() for p in model.parameters() if p.dim() > 1)  # weights only
loss = criterion(model(inputs), labels) + l1_lambda * l1_penalty
```

## 4.4 Quiz

1. What is the primary purpose of regularization?
   A. Increase model complexity · B. Reduce overfitting · C. Increase training data size · D. Increase learning rate
2. Which formula is L1 regularization?
   A. $\lambda\sum w^2$ · B. $\lambda\sum\lvert w\rvert$ · C. $\sum (w-y)^2$ · D. $\lambda\sum\sqrt{w}$
3. Which formula is L2 regularization?
   A. $\lambda\sum\lvert w\rvert$ · B. $\lambda\sum w^2$ · C. $\sum w$ · D. $\lambda\sum\log w$
4. What is a key characteristic of L1?
   A. Always increases weights · B. Encourages sparse weights · C. Removes the loss function · D. Raises the learning rate
5. What is the main effect of L2?
   A. Makes weights smaller · B. Makes every weight zero · C. Removes training data · D. Increases model depth
6. What happens when $\lambda=0$?
   A. Maximum regularization · B. No regularization penalty · C. All weights become zero · D. The model cannot train
7. Which technique is also called Ridge?
   A. L1 · B. L2 · C. Dropout · D. Early stopping
8. Which technique combines L1 and L2?
   A. Momentum · B. Elastic Net · C. Dropout · D. Batch normalization
9. Which gradient contribution belongs to L2?
   A. $\lambda\,\mathrm{sign}(w)$ · B. $2\lambda w$ · C. $\lambda/w$ · D. $w^2$
10. What can happen if regularization is too strong?
    A. Overfitting always increases · B. Underfitting · C. Training data increases · D. Learning rate becomes zero

<details>
<summary>Answer key</summary>

1. B 2. B 3. B 4. B 5. A 6. B 7. B 8. B 9. B 10. B

</details>

## 4.5 Revision table

![L1 vs. L2 per-weight penalty contributions and quick revision summary](../assets/images/l1-l2-penalty-comparison.png)

| Concept        | Remember                               |
| -------------- | -------------------------------------- |
| Regularization | Controls model complexity              |
| Overfitting    | Model memorizes training data          |
| L1             | Absolute-value penalty                 |
| L2             | Squared-weight penalty                 |
| Sparsity       | Many weights become zero               |
| Weight decay   | Shrinks weight magnitude each step     |
| Lambda         | Controls penalty strength              |
| Elastic Net    | Combines L1 and L2                     |
| Tuning         | Choose $\lambda$ using validation data |

## 4.6 Formula sheet

| Item             | Formula                                                           |
| ---------------- | ----------------------------------------------------------------- |
| General          | $J(W)=L(W)+\lambda R(W)$                                          |
| L1               | $J(W)=L(W)+\lambda\sum_i\lvert w_i\rvert$                         |
| L2               | $J(W)=L(W)+\lambda\sum_i w_i^2$                                   |
| L1 gradient term | $\lambda\,\mathrm{sign}(w_i)$                                     |
| L2 gradient term | $2\lambda w_i$                                                    |
| Elastic Net      | $J(W)=L(W)+\lambda_1\sum_i\lvert w_i\rvert+\lambda_2\sum_i w_i^2$ |

**Main takeaway:** L1 encourages sparse weights by potentially setting some to zero, while L2 discourages large weights by shrinking them. Both help networks generalize to unseen data.

---
Previous: [Regularization in Neural Networks](03-regularization-in-neural-networks.md) · Next: [Foundations and Architecture](../04-convolutional-neural-networks/01-foundations-and-architecture.md)
