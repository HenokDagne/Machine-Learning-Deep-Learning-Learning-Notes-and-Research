# 1. Fundamentals of Image Classification

## 1.1 Core concepts

| Concept              | Meaning                                                       |
| -------------------- | ------------------------------------------------------------- |
| Computer vision      | Getting computers to extract meaning from visual data         |
| Image classification | Assigning an image to one of a fixed set of categories        |
| Pixel                | Smallest element of an image, stored as a number              |
| RGB channels         | Red, green, and blue intensity layers that combine into color |
| Class                | A category the model can predict                              |
| Feature              | Information the model uses to decide                          |
| Label                | The correct category for a training example                   |

A computer does not "see" a cat. It sees a grid of numbers. A $32\times32$ RGB image is an array of shape $32\times32\times3$, which is $3{,}072$ values, each usually between 0 and 255.

![How a computer sees an RGB image tensor and dataset splits](../assets/images/image-rgb-tensor.png)

## 1.2 Why classification is hard

Five core challenges:

1. **Viewpoint variation:** the same object looks different from different angles.
2. **Illumination:** lighting changes every pixel value.
3. **Scale:** objects appear at different sizes.
4. **Occlusion:** part of the object is hidden.
5. **Deformation:** flexible objects change shape (a cat curled up vs. stretched out).

Also keep in mind background clutter, large variation within a class, similarity between different classes, and image noise.

## 1.3 Why we learn instead of writing rules

You could try to hand-code rules for "what makes a cat," but cats come in endless poses, colors, and lighting. The rules never end. The **data-driven approach** replaces rules with examples:

1. Collect many labeled images.
2. Train a model to find patterns.
3. Use the trained model to classify new images.

### Supervised vs. unsupervised

- **Supervised learning:** training data has labels (this course).
- **Unsupervised learning:** no labels; the model finds structure on its own.

## 1.4 Preparing a dataset

- Collect and label data
- Clean it (remove duplicates, fix bad labels)
- Resize images to a common size
- Normalize pixel values (for example scale to 0–1, or subtract the mean)
- Augment (flips, crops, small rotations) to add variety

## 1.5 Splitting the data

| Set        | Purpose                                  |
| ---------- | ---------------------------------------- |
| Training   | Learn the model's parameters             |
| Validation | Tune hyperparameters                     |
| Test       | Final, honest evaluation (touch it once) |

Never tune your model on the test set. Doing so leaks information and makes your reported accuracy too optimistic.

```mermaid
flowchart LR
    RAW["Raw Labeled Dataset"] --> PREP["Resize, Normalize & Augment"]
    PREP --> TR["Training Set (Learn Parameters)"]
    PREP --> VAL["Validation Set (Tune Hyperparameters)"]
    PREP --> TS["Test Set (Final Honest Score)"]
    TR --> MOD["Trained Model"]
    VAL --> MOD
    MOD --> TS
```

## 1.6 Evaluation basics

- **Accuracy:** fraction of correct predictions
- **Error rate:** $1-\text{accuracy}$
- **Confusion matrix:** table of true vs. predicted classes, showing which classes get mixed up

For each class you can also compute:

$$\text{Precision}=\frac{TP}{TP+FP},\quad \text{Recall}=\frac{TP}{TP+FN},\quad F_1=\frac{2\cdot\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}$$

Accuracy alone can mislead on imbalanced data, so check precision and recall too.

## Practice

1. Calculate the number of values in a $32\times32$ RGB image (answer: 3,072).
2. Build a tiny labeled dataset with three classes (cat, dog, car) and split it into training, validation, and test sets.

---
Previous: [Challenges and Practice](../01-modern-deep-learning/05-challenges-and-practice.md) · Next: [K-Nearest Neighbors](02-knn.md)
