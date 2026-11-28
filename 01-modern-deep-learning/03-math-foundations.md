# 3. Mathematical Foundations

## 3.1 The artificial neuron

A neuron computes a weighted sum of its inputs plus a bias, then applies an activation function $f$:

$$z = \sum_{i=1}^{n} w_i x_i + b, \qquad a = f(z)$$

- $x_i$ are the input features
- $w_i$ are the weights
- $b$ is the bias
- $a$ is the neuron's output

```mermaid
flowchart LR
    X1["x1"] -->|"w1"| SUM["Weighted Sum (z = Σ w·x + b)"]
    X2["x2"] -->|"w2"| SUM
    XN["xn"] -->|"wn"| SUM
    B["Bias (b)"] --> SUM
    SUM --> ACT["Activation f(z)"]
    ACT --> OUT["Output a"]
```

## 3.2 Activation functions

Without a nonlinear activation, stacking layers would collapse into a single linear transformation, no matter how deep the network is. Activations are what give depth its power.

| Function | Formula | Notes |
|---|---|---|
| Sigmoid | $\sigma(z)=\dfrac{1}{1+e^{-z}}$ | Output in (0, 1); can saturate and slow learning |
| Tanh | $\tanh(z)$ | Output in (−1, 1); zero-centered |
| ReLU | $\max(0,z)$ | Simple, fast, the usual default for hidden layers |
| Leaky ReLU | $\max(\alpha z, z)$ | Lets a small gradient through for negative inputs |
| Softmax | $\dfrac{e^{z_i}}{\sum_j e^{z_j}}$ | Turns scores into class probabilities at the output |

## 3.3 Loss functions

A loss function turns "how wrong is the prediction?" into a single number that training tries to minimize.

- **Mean squared error (regression):** $L=\frac{1}{N}\sum_i (y_i-\hat y_i)^2$
- **Binary cross-entropy (two classes):** $L=-\big[y\log\hat y+(1-y)\log(1-\hat y)\big]$
- **Categorical cross-entropy (many classes):** $L=-\sum_{c} y_c\log\hat y_c$

Cross-entropy punishes confident wrong answers heavily, which is why it is the standard for classification.

## 3.4 How a network learns

![Artificial neuron forward pass and backpropagation training loop](../assets/images/neural-network-loop.jpg)

1. **Forward propagation:** compute predictions layer by layer.
2. **Loss calculation:** measure the error.
3. **Backpropagation:** use the chain rule to compute the gradient of the loss with respect to every weight.
4. **Gradient descent update:**

$$w \leftarrow w - \alpha \frac{\partial L}{\partial w}$$

Here $\alpha$ is the learning rate. Details are in [Course 2, Optimization](../02-image-classification/05-optimization.md).

## 3.5 Optimization and generalization

| Term | Meaning |
|---|---|
| Learning rate | Step size of each update. Too high diverges, too low crawls |
| Batch size | Number of examples used per update |
| Epoch | One full pass through the training set |
| Overfitting | Great training score, poor validation score. The model memorized noise |
| Underfitting | Poor on both. The model is too simple or undertrained |
| Generalization | Performance on data the model has never seen |

Always compare training and validation curves. A growing gap between them is the classic sign of overfitting.

---
Previous: [The Modern Era](02-modern-era.md) · Next: [Applications](04-applications.md)
