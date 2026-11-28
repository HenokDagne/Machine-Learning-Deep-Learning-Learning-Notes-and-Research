# 1. Overfitting and Generalization

## 1.1 What a model does

A model learns patterns from training data so it can predict on data it has not seen:

$$\hat y=f(x;W)$$

- $x$: input (for example an image)
- $W$: the model's weights
- $f$: the function or neural network
- $\hat y$: the prediction

The weights are found by minimizing a loss function.

## 1.2 Loss functions

A loss function measures how far predictions are from the truth.

| Actual | Predicted | Loss |
| ------ | --------- | ---- |
| Cat    | Cat       | Low  |
| Cat    | Dog       | High |
| Dog    | Dog       | Low  |
| Dog    | Cat       | High |

For classification, the standard choice is cross-entropy:

$$L=-\sum_{i=1}^{C}y_i\log(\hat y_i)$$

where $C$ is the number of classes, $y_i$ is the true class indicator, and $\hat y_i$ is the predicted probability.

Minimizing training loss alone does **not** guarantee good performance on new data. That gap is the whole reason regularization exists.

## 1.3 Underfitting, good fit, overfitting

|              | Training performance | Unseen-data performance | What is happening                                    |
| ------------ | -------------------- | ----------------------- | ---------------------------------------------------- |
| Underfitting | Poor                 | Poor                    | Model too simple to capture the pattern              |
| Good fit     | Good                 | Good                    | Model learned real structure                         |
| Overfitting  | Excellent            | Poor                    | Model memorized noise and quirks of the training set |

![Underfitting, Good Fit, and Overfitting comparison](../assets/images/underfitting-overfitting.jpg)

## 1.4 Bias and variance

| Concept                | Meaning                                               |
| ---------------------- | ----------------------------------------------------- |
| High bias              | Model is too simple; systematic errors                |
| High variance          | Model is too sensitive to the particular training set |
| Low bias, low variance | Captures real patterns and generalizes                |

Regularization mainly reduces variance by limiting how complex the model can get.

```mermaid
flowchart LR
    U["Too Simple -> High Bias (Underfitting)"] --> G["Balanced Complexity -> Good Generalization"]
    G --> O["Too Complex -> High Variance (Overfitting)"]
```

## 1.5 Why overfitting happens

1. Too many parameters compared with the amount of data.
2. Too few training examples.
3. Noisy or irrelevant input features.
4. A model more complex than the problem needs.
5. Training for too long without watching validation performance.

**Key question:** how do we stop a model from learning needlessly complicated patterns? The answer is to make complexity costly. That is regularization.

---
Previous: [Implementation and Project](../02-image-classification/06-implementation-and-project.md) · Next: [L1 and L2](02-l1-and-l2.md)
