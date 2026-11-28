# 3. GAN Variants, Evaluation, and PyTorch Implementation

## 3.1 Major GAN architectures

Vanilla MLPs struggle to generate sharp images. Researchers introduced specialized architectures to stabilize training and add control:

![Key GAN Architectures at a Glance](../assets/images/gan-variants-comparison.png)

| Variant                    | Key Idea                                                                                                       | What It Enables                                                       |
| -------------------------- | -------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| **DCGAN** (2015)           | Replaces pooling/dense layers with strided convolutions, transposed convolutions, `BatchNorm`, and `LeakyReLU` | Crisp, stable image generation                                        |
| **Conditional GAN (cGAN)** | Feeds class label $y$ (or text/image) into both $G(z, y)$ and $D(x, y)$                                        | Controlled generation (e.g., "generate a `7`")                        |
| **WGAN / WGAN-GP** (2017)  | Replaces JS divergence with Wasserstein (Earth Mover's) distance + gradient penalty                            | Smooth, meaningful loss curves and far less mode collapse             |
| **CycleGAN** (2017)        | Uses two Generators and a **cycle-consistency loss** ($F(G(x)) \approx x$)                                     | Unpaired image-to-image translation (e.g., horse ↔ zebra)             |
| **StyleGAN** (2018+)       | Maps $z$ to an intermediate style space $w$ injected at every resolution via AdaIN                             | Photorealistic faces and fine-grained control of pose, hair, lighting |

```mermaid
flowchart LR
    Z["Noise z"] --> M["Mapping Network"] --> W["Style Vector w"]
    W -->|"Injects style at each scale"| S1["4x4 -> 8x8 -> ... -> 1024x1024"]
    S1 --> IMG["High-Res Image"]
```

## 3.2 How we evaluate GANs

Accuracy does not apply to generated images. Two standard metrics are:

- **Inception Score (IS):** checks whether generated images look sharp and recognizable (low entropy per image) and diverse across classes (high marginal entropy).
- **Fréchet Inception Distance (FID):** compares the feature distribution of real images and generated images inside a pretrained Inception network. **Lower FID is better** (FID = 0 means identical distributions).

## 3.3 PyTorch implementation (Vanilla GAN on MNIST)

Below is a minimal, self-contained PyTorch GAN that learns to generate handwritten digits ($28\times28$):

```python
import torch
import torch.nn as nn

LATENT_DIM = 64
IMG_DIM = 28 * 28  # 784 pixels flattened

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, IMG_DIM),
            nn.Tanh(),  # outputs in [-1, 1] matching normalized images
        )

    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(IMG_DIM, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),  # probability in (0, 1)
        )

    def forward(self, x):
        return self.net(x)

# Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
G = Generator().to(device)
D = Discriminator().to(device)

criterion = nn.BCELoss()
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

def train_step(real_images):
    batch_size = real_images.size(0)
    real_images = real_images.view(batch_size, -1).to(device)
    real_labels = torch.ones(batch_size, 1, device=device)
    fake_labels = torch.zeros(batch_size, 1, device=device)

    # --- 1. Train Discriminator: maximize log(D(x)) + log(1 - D(G(z))) ---
    z = torch.randn(batch_size, LATENT_DIM, device=device)
    fake_images = G(z).detach()  # detach so gradients do not flow into G

    loss_real = criterion(D(real_images), real_labels)
    loss_fake = criterion(D(fake_images), fake_labels)
    loss_D = loss_real + loss_fake

    opt_D.zero_grad()
    loss_D.backward()
    opt_D.step()

    # --- 2. Train Generator: maximize log(D(G(z))) ---
    z = torch.randn(batch_size, LATENT_DIM, device=device)
    loss_G = criterion(D(G(z)), real_labels)  # wants D to predict 1 (real)

    opt_G.zero_grad()
    loss_G.backward()
    opt_G.step()

    return loss_D.item(), loss_G.item()
```

### Practical tips when running this
- **Normalize images to `[-1, 1]`** to match the Generator's `Tanh()` output.
- **Use `betas=(0.5, 0.999)` in Adam** (standard DCGAN setting) to prevent oscillations.
- **Always `.detach()` fake samples** when updating $D$, otherwise PyTorch backpropagates into $G$ unnecessarily.

---
Previous: [Math and Training Dynamics](02-math-and-training.md) · Back to [Table of Contents](../README.md)
