# 2. The Modern Era of Deep Learning

## 2.1 A short history

| Period | Milestone |
|---|---|
| 1940s–50s | First mathematical neuron models (McCulloch and Pitts, 1943); the perceptron (Rosenblatt, 1958) |
| 1970s | First **AI winter**: limits of simple perceptrons and unmet promises reduce funding and interest |
| 1986 | Backpropagation is popularized, making multilayer networks trainable |
| Late 1980s–1990s | Second slowdown; other methods such as support vector machines dominate. LeNet-5 (1998) shows CNNs work for digit recognition |
| 2006 onward | Renewed interest in deep networks, helped by better training methods |
| 2012 | **AlexNet** wins the ImageNet challenge by a large margin and starts the modern deep learning wave |

```mermaid
flowchart LR
    M1["1943–58: McCulloch-Pitts & Perceptron"] --> M2["1970s: First AI Winter"]
    M2 --> M3["1986: Backpropagation"]
    M3 --> M4["1998: LeNet-5 CNN"]
    M4 --> M5["2012: AlexNet (ImageNet)"]
```

## 2.2 Three drivers behind the revolution

Deep learning did not take off because of one invention. Three things matured together.

![History and three drivers of modern deep learning](../assets/images/dl-three-drivers.png)

```mermaid
flowchart TD
    A["GPU Compute (Parallel Matrix Ops)"] --> D["Modern Deep Learning"]
    B["Large-Scale Data (e.g., ImageNet)"] --> D
    C["Algorithmic Advances (ReLU, Adam, ResNet)"] --> D
```

### A. Computational power

- A CPU has a few powerful cores built for general tasks. A **GPU** has thousands of simpler cores built to do many identical calculations in parallel.
- Neural network training is mostly large matrix multiplication, which is exactly what GPUs are good at.
- NVIDIA's CUDA platform made GPUs practical for general computing.
- Compute is often measured in **FLOPS** (floating-point operations per second). More FLOPS means larger models and faster experiments, but also higher cost.

### B. Large-scale data

- Deep networks have millions of parameters and need many examples to learn well.
- **ImageNet** supplied that scale for vision (see below).
- Data splits matter: a **training** set to learn from, a **validation** set to tune choices, and a **test** set for the final honest score.
- Quantity is not enough. Data quality and diversity decide whether a model works outside the lab.

### C. Algorithmic improvements

- Backpropagation made training deep networks systematic.
- ReLU activations reduced the vanishing-gradient problem that slowed older sigmoid networks.
- Better optimizers (momentum, Adam) made training faster and more stable.
- Better architectures (convolutions, residual connections) fit the structure of real data.
- Regularization (dropout, weight penalties) reduced overfitting. See [Course 3](../03-regularization/README.md).

## 2.3 ImageNet and AlexNet

**ImageNet** is a dataset of millions of labeled images organized into thousands of categories. The **ImageNet Large Scale Visual Recognition Challenge (ILSVRC)** used about 1.2 million training images across 1,000 classes and became the main benchmark for image classification.

**AlexNet** (Krizhevsky, Sutskever, and Hinton, 2012) entered ILSVRC 2012 and cut the top-5 error rate to roughly 15%, while the next best entry was around 26%. Its main ingredients were:

- a deep CNN trained end to end on raw pixels,
- ReLU activations,
- dropout for regularization,
- data augmentation,
- training on GPUs, which made a network of that size feasible.

AlexNet mattered because it showed that learned features could beat years of hand-engineered computer vision, and it pushed the field toward deep networks almost overnight.

---
Previous: [Introduction](01-introduction.md) · Next: [Math Foundations](03-math-foundations.md)
