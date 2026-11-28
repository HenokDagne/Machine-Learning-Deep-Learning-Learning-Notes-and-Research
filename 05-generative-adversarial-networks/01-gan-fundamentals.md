# 1. GAN Fundamentals

## 1.1 Discriminative vs. generative models

Most models in Courses 2–4 are **discriminative**: they take an image $x$ and predict a label $y$ (for example, "cat" or "dog"). They learn the **decision boundary** between classes, $P(y \mid x)$.

A **generative** model instead learns the underlying **data distribution** $P(x)$ (or $P(x \mid y)$) so that it can **synthesize brand-new samples** that look like they came from the training set.

| Aspect                 | Discriminative Model                  | Generative Model (GAN)                 |
| ---------------------- | ------------------------------------- | -------------------------------------- |
| Goal                   | Classify or predict a label from data | Generate new, realistic data samples   |
| Learns                 | Decision boundary $P(y \mid x)$       | Data distribution $p_{\text{data}}(x)$ |
| Example input → output | Image → `"cat"` (92%)                 | Random noise $z$ → New cat image       |
| Examples               | Linear classifier, ResNet, ViT        | GAN, VAE, Diffusion model              |

```mermaid
flowchart LR
    subgraph Discriminative["Discriminative Model"]
        DX["Image x"] --> DM["Classifier"] --> DY["Label y ('Cat')"]
    end
    subgraph Generative["Generative Model (GAN)"]
        GZ["Random Noise z"] --> GM["Generator G"] --> GX["New Image G(z)"]
    end
```

## 1.2 The core intuition: counterfeiter vs. detective

Introduced by Ian Goodfellow et al. (2014), a **Generative Adversarial Network (GAN)** trains two neural networks simultaneously in a zero-sum competition:

1. **The Generator ($G$) — the counterfeiter:** starts from a random noise vector $z$ (sampled from a simple distribution like a Gaussian $\mathcal{N}(0, I)$) and transforms it into a fake sample $G(z)$ trying to look real.
2. **The Discriminator ($D$) — the detective:** acts as a binary classifier that receives either a real image $x$ from the dataset or a fake image $G(z)$ from the Generator, and outputs a probability $D(x) \in [0, 1]$ representing how likely the input is **real** (`1` = real, `0` = fake).

At first, the Generator produces pure static and the Discriminator spots fakes effortlessly. Over thousands of iterations:
- The **Discriminator** gets better at spotting subtle flaws in fake images.
- The **Generator** uses the Discriminator's feedback (via backpropagation) to fix those flaws and produce sharper, more realistic images.

Eventually, the Generator becomes so good that the Discriminator cannot tell real from fake and can only guess at 50% ($D(x) = 0.5$).

## 1.3 GAN architecture

![Generative Adversarial Network Architecture](../assets/images/gan-architecture.png)

### The Generator $G(z)$
- **Input:** a low-dimensional **latent vector** $z \sim p_z(z)$ (e.g., 100 random numbers).
- **Task:** upsample and reshape $z$ (using dense layers or transposed convolutions) into a full-size sample (e.g., a $64\times64\times3$ image).
- **Never sees real images directly:** $G$ only learns what "real" looks like from the gradients passed back through $D$.

### The Discriminator $D(x)$
- **Input:** a data sample (either real $x \sim p_{\text{data}}$ or fake $G(z)$).
- **Task:** downsample and extract features (just like a standard CNN classifier) to output a single scalar probability $D(x) \in (0, 1)$ via a sigmoid layer.

```mermaid
sequenceDiagram
    participant Z as Latent Noise z
    participant G as Generator G
    participant D as Discriminator D
    participant R as Real Dataset

    Z->>G: Sample random vector z
    G->>D: Fake sample G(z)
    R->>D: Real sample x
    D-->>D: Step 1: Update D to output 1 for x, 0 for G(z)
    D-->>G: Step 2: Freeze D, pass gradients to G so D(G(z)) -> 1
```

## 1.4 Real-world applications of GANs

- **Image synthesis & super-resolution:** turning low-resolution photos into sharp high-resolution images (SRGAN).
- **Image-to-image translation:** changing day to night, sketches to photos, or horses to zebras (Pix2Pix, CycleGAN).
- **Data augmentation:** generating synthetic medical scans or rare edge-case images to improve classifier training.
- **Art, design, and editing:** realistic face editing, style transfer, and texture synthesis (StyleGAN).

---
Previous: [Practical CNN Implementation](../04-convolutional-neural-networks/05-implementation.md) · Next: [Math and Training Dynamics](02-math-and-training.md)
