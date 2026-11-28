# 4. Softmax and Cross-Entropy Loss

## 4.1 Scores are not probabilities

A linear classifier outputs raw **scores** (also called **logits**). They can be negative, they do not sum to 1, and their size is hard to interpret. To train and to report confidence, we convert them into probabilities.

## 4.2 The Softmax function

$$P(y=i\mid x)=\frac{e^{s_i}}{\sum_j e^{s_j}}$$

Exponentiating makes every value positive. Dividing by the total makes them sum to 1.

### Worked example

Scores: $s=[2.0,\;1.0,\;0.1]$

| Step | Class 0 | Class 1 | Class 2 |
|---|---|---|---|
| $e^{s}$ | 7.389 | 2.718 | 1.105 |
| Sum | 11.212 | | |
| Probability | 0.659 | 0.242 | 0.099 |

![Softmax probabilities and cross-entropy loss curve](../assets/images/softmax-crossentropy-curve.png)

```mermaid
flowchart LR
    S["Raw Scores (Logits): [2.0, 1.0, 0.1]"] --> E["Exponentiate: [7.389, 2.718, 1.105]"]
    E --> N["Divide by Sum (11.212)"]
    N --> P["Probabilities: [0.659, 0.242, 0.099]"]
    P --> L["Cross-Entropy Loss: -log(p_true)"]
```

### Numerical stability

Large scores make $e^{s}$ overflow. Subtracting the maximum score first gives the same result and avoids this:

```python
def softmax(scores):
    shifted = scores - scores.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)
```

## 4.3 Cross-entropy loss

For one example whose correct class is $y_i$:

$$L_i=-\log P(y_i\mid x_i)$$

For a dataset of $N$ examples:

$$L=-\frac{1}{N}\sum_{i=1}^{N}\log P(y_i\mid x_i)$$

How to read it:

- Correct class probability near 1 → $-\log(1)=0$, **low loss**.
- Correct class probability near 0 → $-\log(p)$ grows without bound, **high loss**.

Using the example above, if the true class is 0 the loss is $-\ln 0.659\approx0.417$. If the true class were 2, the loss would be $-\ln 0.099\approx2.31$.

With one-hot labels this is the same as the general form $-\sum_c y_c\log\hat y_c$, since only the correct class term survives.

## 4.4 Softmax vs. cross-entropy

| Softmax | Cross-entropy |
|---|---|
| Converts scores into probabilities | Measures how wrong those probabilities are |
| Used at prediction and training time | Used during training |
| Output: a probability distribution | Output: a single loss value |

## Practice

Implement both in NumPy and test them with different score vectors. Check that very confident wrong predictions give large loss.

---
Previous: [Linear Classifiers](03-linear-classifiers.md) · Next: [Optimization](05-optimization.md)
