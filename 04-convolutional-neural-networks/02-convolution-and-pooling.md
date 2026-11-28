# 2. Convolution, Activation, and Pooling

## 2.1 The convolution operation

A **kernel** (or **filter**) is a small matrix of weights, for example $3\times3$. To convolve:

1. Place the kernel over a patch of the image.
2. Multiply each kernel value by the matching pixel (element-wise).
3. Add up the products. That sum is one output value.
4. Slide the kernel to the next position and repeat.

The grid of outputs is a **feature map**. It shows where in the image the filter's pattern was found.

![CNN convolution kernel, ReLU activation, and 2x2 max pooling](../assets/images/cnn-convolution-pooling.jpg)

**Example.** Kernel $\begin{bmatrix}1&0&-1\\1&0&-1\\1&0&-1\end{bmatrix}$ responds strongly to vertical edges: it gives a large value where the left side is bright and the right side is dark.

> Deep learning libraries actually compute *cross-correlation* (no kernel flip) and call it convolution. Since the kernel is learned, the difference does not matter in practice.

## 2.2 Key parameters

| Parameter | Meaning |
|---|---|
| Kernel size | Patch size, commonly $3\times3$ or $5\times5$ |
| Stride | How many pixels the kernel moves each step |
| Padding | Zeros added around the border |
| Valid padding | No padding; output shrinks |
| Same padding | Padding chosen so output keeps the input size (stride 1) |

**Output size:**

$$O=\left\lfloor\frac{N+2P-K}{S}\right\rfloor+1$$

where $N$ is input size, $P$ padding, $K$ kernel size, and $S$ stride.

| Input $N$ | $K$ | $P$ | $S$ | Output $O$ |
|---|---|---|---|---|
| 32 | 5 | 0 | 1 | 28 |
| 32 | 3 | 1 | 1 | 32 |
| 32 | 3 | 1 | 2 | 16 |

## 2.3 Multiple channels and filters

- For an RGB input, each filter is 3D: $K\times K\times3$. It slides over the image but sums across all three channels, producing **one** feature map.
- Using many filters produces many feature maps, which become the channels of the next layer.
- **Parameter count** of a conv layer: $(K\times K\times C_{in}+1)\times C_{out}$. For $3\times3$ filters, 3 input channels, 64 filters: $(27+1)\times64=1{,}792$.
- The same filter weights are reused everywhere (parameter sharing).

## 2.4 Activation: ReLU

$$f(x)=\max(0,x)$$

ReLU keeps positive responses and zeros out negative ones, applied to every value in the feature map. It is cheap, helps gradients flow, and is the default in CNNs. Alternatives: sigmoid, tanh, leaky ReLU (for hidden layers), and Softmax (for multi-class output).

## 2.5 Pooling

Pooling shrinks feature maps. It reduces computation and makes the network a bit less sensitive to small shifts.

| Type | What it does |
|---|---|
| Max pooling | Keeps the largest value in each window |
| Average pooling | Keeps the average of each window |
| Global average pooling | Averages each whole feature map to a single number |

A $2\times2$ max pool with stride 2 halves height and width: a $28\times28$ map becomes $14\times14$.

```mermaid
flowchart LR
    I["Input Patch (5x5)"] -->|"3x3 Kernel"| FM["Feature Map (3x3)"]
    FM -->|"ReLU: max(0, x)"| R["Activated Map (3x3)"]
    R -->|"2x2 Max Pool"| P["Pooled Output (2x2)"]
```

**Trade-off:** pooling discards detail. Too much of it can lose information needed for fine-grained tasks.

---
Previous: [Foundations and Architecture](01-foundations-and-architecture.md) · Next: [Features and Classification](03-features-and-classification.md)
