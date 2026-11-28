# 3. Features and Classification

## 3.1 How CNNs learn visual features

CNNs build understanding in layers:

| Depth | What the filters detect |
|---|---|
| Early layers | Edges, lines, color blobs |
| Middle layers | Textures, corners, simple shapes |
| Deep layers | Object parts and whole-object patterns (eyes, wheels, faces) |

![CNN feature hierarchy from raw pixels to class probabilities](../assets/images/cnn-feature-hierarchy.jpg)

Nobody programs these detectors. They emerge from training. Early filters in many networks look like edge and color detectors, which resembles what is known about early visual processing in animals.

## 3.2 Feature maps

- Each filter produces one feature map.
- Different filters respond to different patterns.
- Feature maps get **smaller in height and width** but **deeper in channels** as you go through the network, for example $32\times32\times3 \to 16\times16\times32 \to 8\times8\times64$.

## 3.3 Receptive field

The **receptive field** of a neuron is the region of the original image that can influence it.

- A neuron in the first conv layer with a $3\times3$ kernel sees a $3\times3$ patch.
- Stacking layers (and pooling) expands what deeper neurons see.
- Two stacked $3\times3$ convolutions cover a $5\times5$ region, three cover $7\times7$.

```mermaid
flowchart LR
    P["Input Region (5x5)"] -->|"Layer 1: 3x3 Conv"| L1["Feature Map (3x3)"]
    L1 -->|"Layer 2: 3x3 Conv"| L2["1 Neuron (5x5 Receptive Field)"]
```

So deeper layers combine local information into global understanding.

## 3.4 Flattening

After the last conv/pool block, the feature maps are reshaped into a single vector so dense layers can use them. A $4\times4\times64$ map becomes a vector of length 1,024.

## 3.5 Fully connected layers

Dense layers take the flattened features and learn how combinations of them point to each class. Each neuron connects to every input, so these layers hold many of the network's parameters. Many modern designs replace them with global average pooling to cut parameters.

## 3.6 Output and prediction

| Task | Output layer | Loss |
|---|---|---|
| Binary classification | 1 neuron, sigmoid | Binary cross-entropy |
| Multi-class classification | $C$ neurons, Softmax | Categorical cross-entropy |

The output is a set of class probabilities; the predicted class is the one with the highest probability. See [Softmax and cross-entropy](../02-image-classification/04-softmax-and-loss.md).

---
Previous: [Convolution and Pooling](02-convolution-and-pooling.md) · Next: [Training and Architectures](04-training-and-architectures.md)
