# 2. Math and Training Dynamics

## 2.1 The minimax objective

GAN training is formulated as a **two-player minimax game** with value function $V(D, G)$:

$$\min_{G} \max_{D} V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}(x)}[\log D(x)] + \mathbb{E}_{z \sim p_z(z)}[\log(1 - D(G(z)))]$$

Break this into the two competing goals:

1. **Discriminator $D$ wants to maximize $V(D, G)$:**
   - For real images $x$: push $D(x) \to 1$, so $\log D(x) \to 0$ (maximum).
   - For fake images $G(z)$: push $D(G(z)) \to 0$, so $\log(1 - D(G(z))) \to 0$ (maximum).
2. **Generator $G$ wants to minimize $V(D, G)$:**
   - $G$ only affects the second term. To minimize $\log(1 - D(G(z)))$, $G$ tries to push $D(G(z)) \to 1$ (fooling $D$ into thinking fakes are real).

### Practical non-saturating loss for $G$

Early in training, $G$ is weak and $D(G(z)) \approx 0$. Near $0$, the curve $\log(1 - D(G(z)))$ is very flat, giving **tiny gradients** to $G$. In practice, instead of minimizing $\log(1 - D(G(z)))$, we train $G$ to **maximize $\log D(G(z))$** (equivalently, minimize $-\log D(G(z))$), which has strong gradients early on.

## 2.2 How the distributions converge

![How the Minimax Game Converges to p_g = p_data](../assets/images/gan-minimax-distributions.png)

When $G$ is fixed, the optimal Discriminator is:

$$D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$$

At the global optimum (**Nash equilibrium**), the generated distribution matches the real data distribution ($p_g = p_{\text{data}}$), and the Discriminator can no longer distinguish real from fake:

$$D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_{\text{data}}(x)} = \frac{1}{2} \quad \text{everywhere}$$

At this point, the minimax value reaches $-\log 4 \approx -1.386$.

## 2.3 The alternating training loop

We never update $G$ and $D$ on the exact same backward pass with mixed objectives—we alternate between two distinct steps each iteration:

```mermaid
flowchart TD
    S["Start Mini-Batch Step"] --> D1["1. Freeze G, sample real batch x and noise z"]
    D1 --> D2["2. Compute D loss: BCE(D(x), 1) + BCE(D(G(z)), 0)"]
    D2 --> D3["3. Update Discriminator weights (theta_D)"]
    D3 --> G1["4. Freeze D, sample fresh noise z"]
    G1 --> G2["5. Compute G loss: BCE(D(G(z)), 1)"]
    G2 --> G3["6. Update Generator weights (theta_G)"]
    G3 -->|"Next batch"| S
```

## 2.4 Why GANs are hard to train

Unlike standard supervised learning where a single loss curve goes smoothly down, GANs balance two competing networks. Common failure modes include:

| Failure Mode | What Happens | Common Fixes |
|---|---|---|
| **Vanishing gradients** | $D$ becomes too accurate too fast ($D(G(z)) \to 0$), leaving $G$ with near-zero gradients | Use non-saturating loss ($-\log D(G(z))$), label smoothing, or Wasserstein loss (WGAN) |
| **Mode collapse** | $G$ discovers one or a few outputs that fool $D$ and ignores the rest of the data diversity | Minibatch discrimination, unrolled GANs, WGAN-GP, diverse batch sampling |
| **Non-convergence / oscillation** | $G$ and $D$ chase each other in circles without settling | Lower learning rate, Adam with $\beta_1 = 0.5$, spectral normalization |

![Healthy GAN training vs. vanishing gradients](../assets/images/gan-training-dynamics.png)

### Mode collapse visualized

In **mode collapse**, the real dataset may have many distinct clusters (modes)—for instance, all 10 digits in MNIST—but the Generator collapses to producing only one or two digits repeatedly because they reliably fool the current Discriminator.

![Mode collapse vs. healthy distribution coverage](../assets/images/gan-mode-collapse.png)

---
Previous: [GAN Fundamentals](01-gan-fundamentals.md) · Next: [Variants and Implementation](03-variants-and-implementation.md)
