# 2. K-Nearest Neighbors (KNN)

## 2.1 The idea

KNN classifies a new image by finding the training images most similar to it and letting them vote. It is the simplest data-driven classifier and a good baseline.

- **Instance-based:** it stores the training data instead of learning weights.
- **Lazy:** there is no training step; all work happens at prediction time.
- **Non-parametric:** it makes no assumption about the shape of the data.

![KNN decision boundary comparison for K=1 and K=5](../assets/images/knn-decision-boundary.jpg)

## 2.2 Distance metrics

Similarity is measured by distance.

**L1 (Manhattan):**
$$D_1(x,y)=\sum_{i=1}^{n}|x_i-y_i|$$

**L2 (Euclidean):**
$$D_2(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}$$

L1 depends on the coordinate axes, so rotating the data changes it. L2 does not. Other options include Minkowski distance, cosine similarity, and Hamming distance. Scale your features first, otherwise large-valued features dominate the distance.

## 2.3 Prediction steps

1. Store the training examples.
2. Receive a new image.
3. Compute its distance to every training image.
4. Sort the distances.
5. Take the $K$ nearest.
6. Take a majority vote.
7. Return the winning class.

## 2.4 NumPy implementation

```python
import numpy as np

class KNN:
    def __init__(self, k=3, metric="l2"):
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        self.X = X.astype(np.float32)
        self.y = y

    def _distances(self, x):
        diff = self.X - x
        if self.metric == "l1":
            return np.abs(diff).sum(axis=1)
        return np.sqrt((diff ** 2).sum(axis=1))

    def predict(self, X):
        preds = []
        for x in X.astype(np.float32):
            nearest = np.argsort(self._distances(x))[: self.k]
            votes = np.bincount(self.y[nearest])
            preds.append(votes.argmax())
        return np.array(preds)
```

Images must be flattened first, for example `X.reshape(len(X), -1)`.

## 2.5 Parameters vs. hyperparameters

| Parameters | Hyperparameters |
|---|---|
| Learned during training | Chosen by you |
| Weights, biases | $K$, distance metric, learning rate |

KNN has no learned parameters, only hyperparameters: $K$ and the metric.

## 2.6 Choosing K with cross-validation

When data is limited, **K-fold cross-validation** gives a more reliable estimate than one validation split.

1. Split the training data into $k$ folds (5 is common).
2. For each fold, train on the other folds and validate on this one.
3. Average the validation scores.
4. Pick the hyperparameter value with the best average.

```mermaid
flowchart TD
    D["Full Training Data"] --> F1["Fold 1: Val | Folds 2-5: Train"]
    D --> F2["Fold 2: Val | Folds 1,3-5: Train"]
    D --> F3["Fold 3: Val | Folds 1-2,4-5: Train"]
    D --> F4["Fold 4: Val | Folds 1-3,5: Train"]
    D --> F5["Fold 5: Val | Folds 1-4: Train"]
    F1 & F2 & F3 & F4 & F5 --> AVG["Average Validation Accuracy -> Pick Best K"]
```

**Assignment:** compare $K = 1, 3, 5, 7, 9$ with 5-fold cross-validation and pick the best.

## 2.7 Strengths and limits

- Very simple, no training time.
- Slow at prediction time and memory-hungry, since it keeps all training data.
- Pixel distances are a weak notion of similarity: a shifted or darkened image can look "far" from the original.
- Suffers in high dimensions (the **curse of dimensionality**), where all points start to look equally far apart.

These limits motivate parametric models like the linear classifier.

---
Previous: [Fundamentals](01-fundamentals.md) · Next: [Linear Classifiers](03-linear-classifiers.md)
