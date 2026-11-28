# 1. Introduction to Deep Learning

## 1.1 AI, machine learning, and deep learning

These three terms are nested, not interchangeable.

- **Artificial intelligence (AI)** is the broad goal of building systems that perform tasks we associate with human intelligence.
- **Machine learning (ML)** is the part of AI where systems learn patterns from data instead of following hand-written rules.
- **Deep learning (DL)** is the part of ML that uses neural networks with many layers.

```
AI  ⊃  Machine Learning  ⊃  Deep Learning
```

![Nested relationship between AI, Machine Learning, and Deep Learning](../assets/images/ai-ml-dl-venn.jpg)

### Traditional ML vs. deep learning

|                  | Traditional ML                                           | Deep learning                       |
| ---------------- | -------------------------------------------------------- | ----------------------------------- |
| Features         | Designed by hand (e.g. edge detectors, color histograms) | Learned automatically from raw data |
| Data needed      | Works with smaller datasets                              | Usually needs large datasets        |
| Compute          | Modest                                                   | Heavy, often GPU-based              |
| Strength         | Structured, tabular data                                 | Images, audio, text                 |
| Interpretability | Often easier                                             | Often harder                        |

The key difference is feature learning. In traditional ML, an engineer decides what to measure. In deep learning, the network figures out what to measure.

## 1.2 What is deep learning?

Deep learning trains artificial neural networks, which are layered functions that transform an input into a prediction. "Deep" refers to the number of layers.

### Building blocks

- **Neuron:** takes several inputs, multiplies each by a weight, adds a bias, and passes the result through an activation function.
- **Weights:** numbers that control how strongly each input matters. They are what the network learns.
- **Bias:** a learned offset that shifts the neuron's output.
- **Activation function:** a nonlinear function that lets the network model complex patterns.
- **Layers:**
  - *Input layer:* receives the raw data (for example pixel values).
  - *Hidden layers:* transform the data step by step.
  - *Output layer:* produces the prediction (for example class probabilities).

### How a network learns

1. Feed in an example and compute a prediction (**forward propagation**).
2. Compare the prediction to the true label using a **loss function**.
3. Work out how each weight contributed to the error (**backpropagation**).
4. Nudge the weights to reduce the error (**gradient descent**).
5. Repeat over many examples until performance stops improving.

```mermaid
flowchart LR
    A["Input Data"] --> B["Forward Propagation"]
    B --> C["Prediction"]
    C --> D["Loss Function (Compare to True Label)"]
    D --> E["Backpropagation (Compute Gradients)"]
    E --> F["Gradient Descent (Update Weights)"]
    F -->|"Repeat over epochs"| B
```

The math behind this loop is in [Math Foundations](03-math-foundations.md).

---
Previous: [Course 1 Overview](README.md) · Next: [The Modern Era](02-modern-era.md)
