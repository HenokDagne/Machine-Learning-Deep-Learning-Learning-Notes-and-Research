# 4. Applications

## 4.1 Computer vision tasks

![Comparison of image classification, object detection, and image segmentation](../assets/images/cv-tasks-comparison.png)

### Image classification
Assign one label to a whole image.

- *Single-label:* each image belongs to exactly one class (cat or dog).
- *Multi-label:* an image can have several labels at once (beach, sunset, people).
- Typical workflow: collect and label data → preprocess → train → evaluate → deploy.

### Object detection
Find *what* is in an image and *where*. The output is a set of **bounding boxes**, each with a class label and a confidence score. Detection handles several objects in one image.

### Image segmentation
Classify every pixel.

- **Semantic segmentation:** label each pixel by class (all "road" pixels together).
- **Instance segmentation:** separate individual objects of the same class (car 1, car 2).
- **Panoptic segmentation:** combines both.

```mermaid
flowchart TD
    IMG["Input Image"] --> CLS["Image Classification: Whole-image label"]
    IMG --> DET["Object Detection: Bounding boxes + labels"]
    IMG --> SEG["Image Segmentation: Per-pixel class masks"]
```

## 4.2 Generative deep learning

**Discriminative models** learn to tell classes apart: given $x$, predict $y$. **Generative models** learn what the data itself looks like, so they can produce new examples.

Common generative applications:

- **Image captioning:** a CNN reads the image and a sequence model writes a description.
- **Neural style transfer:** apply the visual style of one image to the content of another.
- **Image generation:** create new images from noise or from text prompts.
- **GANs:** a generator and a discriminator compete, pushing each other to improve. See [Course 5: Generative Adversarial Networks](../05-generative-adversarial-networks/README.md).
- **Diffusion models:** learn to reverse a gradual noising process to create images.
- **Transformer-based models:** generate images, text, and more by predicting the next piece of a sequence.

## 4.3 Real-world uses

- **Medical imaging:** assisting in spotting tumors, retinal disease, and fractures
- **Astronomy:** finding asteroids, galaxies, and transient events in large survey data
- **Agriculture:** crop monitoring, disease detection, yield estimation
- **Industry:** automated visual inspection and quality control
- **Environment and climate:** satellite monitoring of forests, water, and weather patterns
- **Autonomous systems:** perception for vehicles and robots

---
Previous: [Math Foundations](03-math-foundations.md) · Next: [Challenges and Practice](05-challenges-and-practice.md)
