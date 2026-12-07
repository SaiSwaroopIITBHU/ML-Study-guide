---
title: Convolutional Neural Networks
short: CNNs
subtitle: Teaching computers to see
quip: "A convolution is just a tiny magnifying glass that slides over an image looking for one specific thing. Stack enough magnifying glasses and you can find cats."
learn: Explain why fully connected networks struggle with images and how local connectivity and weight sharing fix it | Compute convolutions by hand, with padding, stride, multiple channels and filters, and count parameters | Use pooling layers and assemble a typical CNN architecture | Describe LeNet, AlexNet, VGG, Inception, ResNet, MobileNet and EfficientNet and their key ideas | Apply transfer learning with pretrained models | Understand object detection (IoU, NMS, YOLO) and segmentation (FCN, U-Net)
mood: wow
---

## Why images need a different architecture

In the 1950s and 60s, David Hubel and Torsten Wiesel discovered that many neurons in the visual cortex have a small **local receptive field**: they react only to stimuli in a limited region of the visual field. Some respond to horizontal lines, some to lines at other orientations; higher-level neurons combine lower-level patterns into more complex ones. This hierarchy inspired the **neocognitron** (1980) and then **convolutional neural networks (CNNs)**, popularised by Yann LeCun's LeNet-5 for reading handwritten cheques in 1998.

Why not just use an MLP on pixels? Two reasons:

1. **Size.** A 1000×1000 colour image has 3 million inputs. A first dense layer of 1,000 neurons would need 3 billion weights.
2. **Structure.** An MLP treats pixels as an unordered list; it has no idea that neighbouring pixels are related, and a cat in the top-left corner is a completely different input from the same cat in the bottom-right.

@fig f23_mlp_vs_cnn | Dense layers waste parameters on images; convolutional layers exploit local structure and reuse the same weights everywhere.

CNNs build in two assumptions (**inductive biases**) that match images: features are **local** (a neuron looks at a small patch), and the same feature can appear **anywhere** (the same weights are reused at every position: **weight sharing**). The result is far fewer parameters and **translation equivariance**: shift the input and the feature maps shift accordingly.

## The convolution operation

A **convolutional layer** slides a small grid of weights, a **filter** (or **kernel**), over the input. At each position it computes the dot product between the filter and the patch beneath it (plus a bias), producing one number. Collecting these numbers over all positions gives a **feature map**: a map of where in the image the filter's pattern occurs.

@fig f23_conv_numeric | A 3×3 vertical-edge filter slid over a 6×6 input. Each output is the sum of element-wise products in the highlighted window.

(Strictly, deep learning uses *cross-correlation*, without flipping the kernel as mathematical convolution does; since the kernel is learned, the distinction doesn't matter.)

Classic image processing used hand-designed filters: Sobel kernels detect edges, averaging kernels blur, others sharpen. **A CNN learns its filters from data.** The first layer typically learns edge and colour detectors, very similar to hand-designed ones; deeper layers learn textures, parts and whole objects.

@fig f23_edge_maps | Hand-designed filters applied to a photo. CNNs learn filters like these automatically.

### Padding and stride

With a $k\times k$ filter on an $n\times n$ input and no padding, the output is $(n-k+1)\times(n-k+1)$: it shrinks, and border pixels are used less. **Zero padding** adds a border of zeros so the output keeps the same size (`padding="same"`); no padding is `"valid"`. The **stride** $s$ is how far the filter moves at each step; stride 2 halves the output size.

$$\text{output size} = \left\lfloor\frac{n + 2p - k}{s}\right\rfloor + 1 .$$

@fig f23_padding_stride | Valid convolution shrinks the output; same padding preserves it; stride 2 downsamples.

### Channels and multiple filters

Real inputs have **channels**: 3 for RGB images, and after the first layer, one channel per filter. A filter always spans **all** input channels: on an RGB image a "3×3" filter is really 3×3×3. Each filter produces **one** output channel; a layer with 64 filters produces 64 feature maps stacked into a 3-D output volume.

$$z_{i,j,k} = b_k + \sum_{u=0}^{f_h-1}\sum_{v=0}^{f_w-1}\sum_{k'=0}^{C_{\text{in}}-1}x_{i\cdot s+u,\;j\cdot s+v,\;k'}\cdot w_{u,v,k',k}$$

@fig f23_volume | A convolutional layer maps a 32×32×3 volume to 32×32×64 with 64 filters of size 3×3×3.

**Parameters** of a conv layer: $(k\cdot k\cdot C_{\text{in}}+1)\cdot C_{\text{out}}$. For 64 filters of 3×3 on RGB: $(27+1)\cdot64 = 1{,}792$, independent of the image size. Memory for activations, however, does scale with image size and is often the bottleneck during training.

### Receptive fields grow with depth

A neuron in layer 2 sees a 3×3 window of layer 1, each of which sees 3×3 pixels, so it effectively sees 5×5 pixels. Stacking layers (and downsampling) grows the **receptive field**, letting deep neurons respond to large structures built from small ones. Two stacked 3×3 convolutions see as much as one 5×5 but with fewer parameters and an extra non-linearity, which is why modern CNNs use small kernels.

@fig f23_receptive | Receptive fields grow layer by layer.

### 1×1 convolutions

A 1×1 convolution looks at a single pixel position across all channels: it's a tiny dense layer applied at every position. It's used to change the number of channels cheaply (bottleneck layers) and to mix information across channels.

```python
from keras import layers
layers.Conv2D(filters=64, kernel_size=3, strides=1, padding="same", activation="relu")
import torch.nn as nn
nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
```

## Pooling layers

A **pooling layer** downsamples feature maps to reduce computation, memory and parameters, and to add a little invariance to small shifts. It has no weights: **max pooling** keeps the largest value in each window; **average pooling** keeps the mean. A 2×2 max pool with stride 2 halves height and width, dropping 75% of the values.

@fig f23_pooling | Max and average pooling over 2×2 windows.

**Global average pooling** averages each entire feature map down to one number, turning a $7\times7\times512$ volume into a 512-vector. Modern CNNs use it before the output layer instead of large dense layers, which cuts parameters dramatically. Pooling destroys precise positional information, which is fine for classification but not for segmentation; many recent architectures replace pooling with strided convolutions.

## A typical CNN architecture

Stack a few convolutional layers (each followed by ReLU, often with batch norm), then a pooling layer, then more convolutional layers, then pooling, and so on. The image gets **smaller but deeper** (more feature maps) as it flows through. At the top, flatten or global-pool, add a dense layer or two (with dropout), and finish with a softmax.

@fig f23_arch | The classic CNN recipe: convolution blocks that shrink spatially and grow in depth, then a small classifier head.

```python
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(64, 7, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.Conv2D(256, 3, padding="same", activation="relu"),
    layers.Conv2D(256, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.Flatten(),
    layers.Dense(128, activation="relu"), layers.Dropout(0.5),
    layers.Dense(64, activation="relu"),  layers.Dropout(0.5),
    layers.Dense(10, activation="softmax")])
```

On Fashion MNIST this reaches about 92% accuracy, clearly better than the MLP of Chapter 20, with far fewer parameters per layer. Note the common pattern of doubling the filters after each pooling layer.

## Landmark architectures

The ImageNet Large Scale Visual Recognition Challenge (ILSVRC, 1.2 million images, 1,000 classes) drove a decade of architecture innovation.

@fig f23_timeline | Approximate top-5 error of winning or landmark models on ImageNet.

- **LeNet-5 (1998):** conv–pool–conv–pool–dense on 32×32 digits; the template for everything since.
- **AlexNet (2012):** much larger and deeper, trained on GPUs, with **ReLU**, **dropout** and **data augmentation**. It cut the error rate dramatically and kicked off the deep-learning era.
- **VGGNet (2014):** extreme simplicity: only 3×3 convolutions, 2×2 pooling, doubling channels; 16–19 layers. Showed that depth with small filters works.
- **GoogLeNet / Inception (2014):** **inception modules** run 1×1, 3×3 and 5×5 convolutions and pooling in parallel and concatenate the results; 1×1 "bottleneck" convolutions keep the cost down. Much deeper than AlexNet with 10× fewer parameters.
- **ResNet (2015):** see below; 152 layers and a winning top-5 error of about 3.6%.
- **Xception and MobileNet:** replace standard convolutions with **depthwise separable convolutions** (a per-channel spatial filter followed by a 1×1 channel-mixing convolution), slashing computation, ideal for phones.
- **SENet (2017):** **squeeze-and-excitation** blocks learn to reweight channels based on global context: a cheap attention mechanism.
- **EfficientNet (2019):** scales depth, width and resolution together with a **compound scaling** rule; excellent accuracy per FLOP.
- **ConvNeXt (2022):** modernises ResNet with ideas borrowed from transformers, competing with **Vision Transformers** (Chapter 31).

@fig f23_inception | An inception module: several filter sizes in parallel, concatenated along the depth.

@fig f23_depthwise | Depthwise separable convolutions split spatial filtering from channel mixing.

### ResNet and residual learning

You might expect deeper networks to always do at least as well as shallower ones (the extra layers could just learn the identity). In practice, before 2015, a plain 56-layer network had *higher training error* than a 20-layer one: the **degradation problem**, an optimisation difficulty, not overfitting.

Kaiming He and colleagues' fix was the **residual block**: add the block's input directly to its output through a **skip (shortcut) connection**, so the block computes

$$\mathbf{y} = F(\mathbf{x}) + \mathbf{x}.$$

The layers now only need to learn the **residual** $F(\mathbf{x}) = \mathbf{y}-\mathbf{x}$. If the identity is best, they just push their weights towards zero, which is easy. And during backprop, gradients flow straight through the shortcuts, so even very deep networks train well. (When shapes differ, the shortcut uses a 1×1 convolution with stride.)

@fig f23_resblock | A residual block. The identity shortcut lets information and gradients bypass the convolutions.

@fig f23_resnet_curve | Without residual connections, deeper networks train worse; with them, deeper networks train better.

Residual connections are now everywhere, including every transformer layer (Chapter 25).

```python
class ResidualUnit(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        self.skip = (nn.Identity() if stride == 1 and c_in == c_out else
                     nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)))
    def forward(self, x):
        return torch.relu(self.main(x) + self.skip(x))
```

## Transfer learning with pretrained models

Training a big CNN from scratch needs millions of labelled images and days of GPU time. But the features a network learns on ImageNet (edges, textures, shapes, object parts) are useful for almost any visual task. **Transfer learning** reuses them:

1. Load a model pretrained on ImageNet, **without its top classifier**.
2. Add a new head for your classes (global average pooling + dense softmax).
3. **Freeze** the pretrained layers and train only the head for a few epochs (the random head's large gradients would otherwise wreck the pretrained weights).
4. **Unfreeze** some or all of the top pretrained blocks and **fine-tune** everything with a much smaller learning rate.

@fig f23_transfer | Transfer learning: keep the pretrained feature extractor, replace and train the head, then optionally fine-tune the top layers.

```python
base = keras.applications.Xception(weights="imagenet", include_top=False)
x = layers.GlobalAveragePooling2D()(base.output)
out = layers.Dense(n_classes, activation="softmax")(x)
model = keras.Model(base.input, out)
for layer in base.layers: layer.trainable = False
model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.1, momentum=0.9),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=valid_ds, epochs=3)
for layer in base.layers[56:]: layer.trainable = True       # unfreeze the top
model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9), ...)
model.fit(train_ds, validation_data=valid_ds, epochs=10)
```

With only a few thousand images (Géron's flowers example has 3,670), this reaches over 90% accuracy, something impossible from scratch. Preprocess inputs exactly as the pretrained model expects (each model has its own `preprocess_input`). In PyTorch, `torchvision.models` and the `timm` library offer hundreds of pretrained backbones.

## Beyond classification

### Classification and localisation

To predict where an object is, add a second head that outputs a **bounding box** (centre x, y, width, height, usually normalised to 0–1), trained with MSE or a dedicated box loss. Evaluate boxes with **Intersection over Union (IoU)**: overlap area divided by union area.

### Object detection

Detecting *multiple* objects requires predicting a variable number of boxes. Key ideas:

- **Non-max suppression (NMS):** detectors produce many overlapping candidate boxes; keep the most confident box and remove others that overlap it above an IoU threshold (e.g. 0.5); repeat.
- **Two-stage detectors** (R-CNN, Fast R-CNN, **Faster R-CNN**): a region proposal network suggests candidate boxes, then a second stage classifies and refines each. Accurate.
- **One-stage detectors** (**YOLO**, SSD, RetinaNet): a single pass predicts boxes and classes on a grid. YOLO divides the image into cells; each cell predicts boxes for objects whose centre lies in it, with **anchor boxes** of typical shapes as starting points. Fast enough for real time.
- **Detection transformers (DETR)** treat detection as set prediction with attention, removing NMS and anchors.
- Detection is scored with **mean Average Precision (mAP)**: area under the precision–recall curve per class, averaged over classes (and often over IoU thresholds, e.g. mAP@0.5:0.95).

@fig f23_iou | Left: IoU. Right: non-max suppression keeps the best of overlapping boxes.

@fig f23_yolo | YOLO's grid: the cell containing an object's centre is responsible for predicting its box.

### Segmentation

**Semantic segmentation** labels every pixel with a class (road, car, pedestrian); **instance segmentation** also separates individual objects (car 1, car 2). **Fully convolutional networks (FCNs)** replace dense layers with convolutions and **upsample** with **transposed convolutions** to get back to full resolution. **U-Net** adds skip connections from each encoder level to the matching decoder level so fine detail survives; it dominates medical image segmentation. **Mask R-CNN** adds a mask head to Faster R-CNN for instance segmentation. Foundation models such as Segment Anything segment objects from simple prompts.

@fig f23_unet | U-Net: an encoder downsamples, a decoder upsamples, and skip connections pass details across.

### Seeing what a CNN sees

To check that a model uses sensible evidence, visualise **feature maps**, the patterns that maximally activate each filter, or **saliency maps** such as **Grad-CAM**, which weights the last convolutional feature maps by the gradient of the class score to highlight the regions that drove the prediction. A husky classifier that turns out to be a "snow detector" is a classic cautionary tale.

@fig f23_gradcam | A saliency heatmap highlights the image regions most responsible for a prediction (illustrative).

!!! fun "CNNs and the tank legend"
    A famous (probably apocryphal) story: the army trained a network to spot camouflaged tanks. It was perfect on test data and useless in the field. All the tank photos had been taken on cloudy days and the empty-forest photos on sunny days. The network had learned to detect weather. Whether or not it happened, it happens constantly in miniature: always check *what* your model is looking at.

!!! summary
    - CNNs use **local receptive fields** and **weight sharing**: few parameters, translation equivariance, hierarchical features.
    - A **convolution** slides learned filters over the input; output size $\lfloor(n+2p-k)/s\rfloor+1$; filters span all input channels; each gives one feature map; parameters $(k^2C_{\text{in}}+1)C_{\text{out}}$.
    - **Pooling** (max/average/global) downsamples; typical CNNs shrink spatially and grow in depth, ending with global pooling + dense + softmax.
    - Landmarks: **LeNet, AlexNet, VGG, Inception, ResNet** (residual connections fix degradation), **MobileNet/Xception** (depthwise separable), **SENet, EfficientNet, ConvNeXt**.
    - **Transfer learning:** freeze a pretrained backbone, train a new head, then fine-tune with a small learning rate.
    - **Detection:** IoU, NMS, two-stage (Faster R-CNN) vs one-stage (YOLO), mAP. **Segmentation:** FCN, transposed convolutions, U-Net, Mask R-CNN. Check models with Grad-CAM.

!!! check
    1. Input 32×32, filter 5×5, padding 0, stride 1. Output size? <span class="ans">Answer: 28×28.</span>
    2. How many parameters in a conv layer with 128 filters of 3×3 on a 64-channel input? <span class="ans">Answer: (3·3·64 + 1)·128 = 73,856.</span>
    3. Why do residual connections help? <span class="ans">Answer: layers learn a residual (easy to make near-identity), and gradients flow directly through shortcuts, so very deep networks train well.</span>
    4. Why freeze pretrained layers when you first add a new head? <span class="ans">Answer: the randomly initialised head produces large gradients that would destroy the useful pretrained weights.</span>
    5. What does non-max suppression do? <span class="ans">Answer: removes duplicate overlapping detections, keeping the most confident box per object.</span>

!!! interview
    - *"Why are CNNs better than MLPs for images?"* Local connectivity, weight sharing, hierarchy, translation equivariance, far fewer parameters.
    - *"Explain ResNet."* Degradation problem; residual blocks y = F(x) + x; gradient highways.
    - *"How would you build an image classifier with 2,000 labelled images?"* Transfer learning from a pretrained backbone + augmentation + fine-tuning.
    - *"What is a 1×1 convolution for?"* Channel mixing/dimensionality reduction at every position.

!!! source
    Based on Géron's published 2nd edition, Chapter 14 (the visual cortex, convolutional layers, filters, stacking feature maps, pooling, CNN architectures LeNet-5 through SENet, ResNet implementation, pretrained models, transfer learning, classification and localisation, object detection, FCNs, YOLO, mAP, semantic segmentation); CampusX *100 Days of Deep Learning* (CNN intuition, convolution operation, padding and strides, pooling, CNN vs ANN, backprop in CNNs, LeNet, data augmentation, pretrained models, transfer learning, Keras functional model); and 3Blue1Brown's discussion of convolutions in image processing.
