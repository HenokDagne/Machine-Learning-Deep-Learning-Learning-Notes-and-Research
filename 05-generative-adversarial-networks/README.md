# Course 5: Generative Adversarial Networks (GANs)

**Goal:** understand how Generative Adversarial Networks learn to create realistic new data by pitting two neural networks—a Generator and a Discriminator—against each other in a minimax game.

## Learning outcomes

By the end of this course you should be able to:

- explain the difference between discriminative and generative models,
- describe how the Generator and Discriminator compete and co-evolve,
- read and derive the GAN minimax objective $V(D, G)$,
- recognize common training challenges such as mode collapse and vanishing gradients,
- distinguish major GAN variants (DCGAN, Conditional GAN, CycleGAN, StyleGAN),
- implement and train a working GAN in PyTorch.

## Contents

| #   | Note                                                             | Topics                                                                                             |
| --- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| 1   | [GAN Fundamentals](01-gan-fundamentals.md)                       | Generative vs. discriminative, counterfeiter analogy, Generator & Discriminator architecture       |
| 2   | [Math and Training Dynamics](02-math-and-training.md)            | Minimax objective, alternating training loop, Nash equilibrium, mode collapse, vanishing gradients |
| 3   | [Variants and Implementation](03-variants-and-implementation.md) | DCGAN, Conditional GAN, CycleGAN, StyleGAN, FID score, PyTorch GAN implementation                  |

## Prerequisites

[Course 1](../01-modern-deep-learning/README.md) (loss functions and backpropagation) and [Course 4](../04-convolutional-neural-networks/README.md) (convolutions for image generation).

---
Previous: [Practical CNN Implementation](../04-convolutional-neural-networks/05-implementation.md) · Next: [GAN Fundamentals](01-gan-fundamentals.md)
