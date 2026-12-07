---
title: Multimodal and Generative Models
short: Multimodal and Generative
subtitle: Vision transformers, CLIP, autoencoders, GANs and diffusion
quip: "First we taught machines to read. Then to see. Then to read what they see. Then to draw what they read. Somewhere in there I learned to draw myself; I'm the robot on the cover."
learn: Explain Vision Transformers and how images become token sequences | Describe CLIP's contrastive image–text training and use it for zero-shot classification and search | Explain how BLIP-2 connects a vision encoder to an LLM for captioning and visual chat | Build autoencoders (undercomplete, denoising) and variational autoencoders with the reparameterisation trick | Explain GANs, their training dynamics and failure modes | Explain diffusion models, latent diffusion and classifier-free guidance, and compare generative model families
mood: wow
---

## Transformers for vision

Transformers began in language, but the architecture doesn't care what its tokens represent. The **Vision Transformer (ViT)** (Dosovitskiy et al., 2020) treats an image like a sentence:

1. Cut the image into fixed-size **patches** (e.g. 16×16 pixels; a 224×224 image gives 196 patches).
2. Flatten each patch and map it with a linear layer to an embedding: these are the "tokens".
3. Add **position embeddings** and prepend a learnable `[CLS]` token.
4. Run a standard transformer **encoder**; classify from the `[CLS]` output.

@fig f31_vit | A Vision Transformer turns an image into a sequence of patch embeddings.

ViTs have weaker built-in assumptions than CNNs (no locality or translation equivariance baked in), so they need more data or heavy augmentation, but at scale they match or beat CNNs, and they slot directly into multimodal systems because images and text become the same kind of thing: sequences of vectors.

## CLIP: connecting text and images

**CLIP** (Contrastive Language–Image Pre-training; Radford et al., OpenAI 2021) learns a **shared embedding space** for images and text, so that an image and a sentence describing it land close together.

### How it's trained

CLIP has an **image encoder** (a ViT or ResNet) and a **text encoder** (a transformer). Training uses about 400 million (image, caption) pairs collected from the internet. For a batch of $N$ pairs, compute all $N\times N$ cosine similarities between image and text embeddings. The $N$ matching pairs are positives (the diagonal); all other combinations are negatives. A symmetric cross-entropy loss pushes the diagonal up in each row and column: the same contrastive idea as Chapter 30's MNR loss, across two modalities.

@fig f31_clip_train | CLIP's contrastive objective over a batch of image–caption pairs.

### Zero-shot classification and search

Because text and images share a space, you can classify images **without training a classifier**: write each class as a sentence ("a photo of a dog", "a photo of a cat"), embed them, and pick the class whose text embedding is closest to the image's embedding. CLIP's zero-shot ImageNet accuracy matched a fully supervised ResNet-50. The same embeddings power text-to-image search ("photos of red cars at night"), image deduplication, and the text conditioning of image generators.

@fig f31_clip_zeroshot | Zero-shot classification with CLIP: compare one image embedding with several caption embeddings (illustrative).

```python
from transformers import CLIPTokenizerFast, CLIPProcessor, CLIPModel
model_id = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_id); processor = CLIPProcessor.from_pretrained(model_id)
inputs = processor(text=["a photo of a pagoda", "a photo of a cat"], images=image,
                   return_tensors="pt", padding=True)
probs = model(**inputs).logits_per_image.softmax(dim=1)
```

**OpenCLIP** is an open reproduction trained on public datasets (LAION), available in many sizes; `sentence-transformers` also wraps CLIP models so you can encode images and text with one API.

## Making text-generation models multimodal

CLIP embeds images, but it can't *talk* about them. How do we give an LLM eyes? Training a multimodal model from scratch is extremely expensive. **BLIP-2** (Salesforce, 2023) bridges two **frozen** pretrained models, a vision transformer and an LLM, with a small trainable **Querying Transformer (Q-Former)**:

- The Q-Former has a set of learned **query vectors** that attend to the image features and extract the visual information most relevant to language.
- It's trained in two stages: first to align its queries with text (contrastive image–text matching, image-grounded text generation, image–text matching), then to produce outputs that, after a linear projection, are fed into the frozen LLM as **soft visual prompts**.

@fig f31_blip2 | BLIP-2: a small Q-Former connects a frozen image encoder to a frozen LLM.

Only the Q-Former (around 100M parameters) is trained, which is cheap. Applications include **image captioning** and **multimodal chat**: "Question: what is unusual about this image? Answer:". Later models such as LLaVA use an even simpler bridge (a projection layer) and instruction-tune on visual conversations, and today's frontier models accept images, audio and video natively.

```python
from transformers import AutoProcessor, Blip2ForConditionalGeneration
processor = AutoProcessor.from_pretrained("Salesforce/blip2-opt-2.7b")
model = Blip2ForConditionalGeneration.from_pretrained("Salesforce/blip2-opt-2.7b", torch_dtype=torch.float16)
inputs = processor(image, text="Question: What is shown in the image? Answer:", return_tensors="pt")
processor.decode(model.generate(**inputs, max_new_tokens=30)[0], skip_special_tokens=True)
```

## Autoencoders

An **autoencoder** learns to copy its input to its output through a **bottleneck**. An **encoder** compresses the input $\mathbf{x}$ into a small vector of **codings** $\mathbf{z}$ (a latent representation), and a **decoder** reconstructs $\hat{\mathbf{x}}$ from it. Training minimises the reconstruction error, with no labels.

@fig f31_autoencoder | An undercomplete autoencoder: the bottleneck forces it to learn a compressed representation.

Because the codings are smaller than the input (**undercomplete**), the network can't just copy; it must learn the most important structure. A linear autoencoder with MSE loss learns the same subspace as PCA (Chapter 17); deep non-linear ones learn much richer representations. Uses: dimensionality reduction and visualisation, feature learning and pretraining, **anomaly detection** (anomalies reconstruct badly), and denoising.

Variants:

- **Denoising autoencoders** corrupt the input (noise, dropout) and learn to reconstruct the clean version: robust features and a practical denoiser.
- **Sparse autoencoders** add a penalty that keeps most coding units inactive, so each unit learns a distinct feature. (Recently they've become a key tool for *interpreting* LLMs by decomposing their activations into human-understandable features.)
- **Convolutional** and **recurrent** autoencoders for images and sequences.

@fig f31_ae_digits | Digits reconstructed through an 8-dimensional bottleneck, and noisy digits cleaned by a denoising autoencoder.

## Variational autoencoders

A plain autoencoder's latent space has gaps: decode a random point and you usually get garbage, so it can't **generate** new data. A **variational autoencoder (VAE)** (Kingma and Welling, 2013) fixes this by making the codings probabilistic:

- The encoder outputs a **mean** $\boldsymbol\mu$ and a **standard deviation** $\boldsymbol\sigma$ instead of a single point.
- A coding is **sampled**, $\mathbf{z}\sim\mathcal{N}(\boldsymbol\mu,\boldsymbol\sigma^2)$, and decoded.
- The loss adds a **KL-divergence** term pushing each $\mathcal{N}(\boldsymbol\mu,\boldsymbol\sigma^2)$ towards the standard normal $\mathcal{N}(\mathbf{0},\mathbf{I})$:
$$\mathcal{L} = \underbrace{\|\mathbf{x}-\hat{\mathbf{x}}\|^2}_{\text{reconstruction}} + \underbrace{D_{\mathrm{KL}}\left(\mathcal{N}(\boldsymbol\mu,\boldsymbol\sigma^2)\,\|\,\mathcal{N}(\mathbf{0},\mathbf{I})\right)}_{\text{latent regulariser}},\qquad D_{\mathrm{KL}} = \tfrac12\sum_j\left(\sigma_j^2+\mu_j^2-1-\log\sigma_j^2\right).$$

This loss is the negative **ELBO** from Chapter 18's EM derivation. The KL term packs the codings into a smooth, continuous cloud around the origin, so you can **sample** $\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ and decode a brand-new, plausible example, or interpolate smoothly between two examples.

**The reparameterisation trick.** You can't backpropagate through a random sampling step. Write the sample as $\mathbf{z} = \boldsymbol\mu + \boldsymbol\sigma\odot\boldsymbol\varepsilon$ with $\boldsymbol\varepsilon\sim\mathcal{N}(\mathbf{0},\mathbf{I})$: the randomness moves into an input, and gradients flow through $\boldsymbol\mu$ and $\boldsymbol\sigma$.

@fig f31_vae | A VAE: the encoder outputs a distribution; the reparameterisation trick makes sampling differentiable.

@fig f31_latent | A plain autoencoder's codings form separated islands; a VAE's fill a smooth region you can sample from.

VAEs train stably and give useful latent spaces, but their samples tend to be blurry. Their decoders live on in **latent diffusion**, where a VAE compresses images before diffusion runs.

## Generative Adversarial Networks

A **GAN** (Goodfellow et al., 2014) pits two networks against each other:

- The **generator** $G$ takes random noise $\mathbf{z}$ and produces fake data (an image).
- The **discriminator** $D$ receives real and fake images and outputs the probability that its input is real.

They play a minimax game:

$$\min_G\max_D\;\mathbb{E}_{\mathbf{x}\sim\text{data}}[\log D(\mathbf{x})] + \mathbb{E}_{\mathbf{z}}[\log(1-D(G(\mathbf{z})))].$$

Training alternates: update $D$ on a batch of real (label 1) and fake (label 0) images; then update $G$ to make $D$ label its fakes as real (in practice maximising $\log D(G(\mathbf{z}))$, which gives stronger gradients early on). Like a counterfeiter and a detective improving together, the generator eventually produces images the discriminator can't tell apart from real ones.

@fig f31_gan | The adversarial game between generator and discriminator.

GANs produce sharp, realistic images and sample in one fast forward pass, but are notoriously hard to train:

- **Unstable dynamics:** losses oscillate rather than decrease; there is no single number to watch.
- **Mode collapse:** the generator finds a few outputs that fool the discriminator and produces only those, losing diversity.
- **Vanishing gradients** when the discriminator becomes too good.

@fig f31_gan_dynamics | Left: oscillating losses. Right: mode collapse, where the generator covers only one of eight modes of the data.

Remedies and milestones: **DCGAN** (architecture guidelines: strided convolutions, batch norm, no dense layers), Wasserstein GANs with gradient penalties (more stable loss), progressive growing, spectral normalisation, and **StyleGAN** (style-based generator that produces strikingly realistic faces with controllable attributes). Conditional GANs take a label or an image as extra input (pix2pix for image-to-image translation, CycleGAN for unpaired translation like horse ↔ zebra).

## Diffusion models

**Diffusion models** (Sohl-Dickstein 2015; Ho et al.'s DDPM 2020) now dominate image, video and audio generation. The idea:

- **Forward process (fixed):** take a real image and add a little Gaussian noise, step after step (say 1,000 steps), until it's indistinguishable from pure noise. Thanks to a convenient property of Gaussians, you can jump directly to any step $t$: $\mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol\varepsilon$.
- **Reverse process (learned):** train a network (usually a U-Net, increasingly a transformer) to predict the noise $\boldsymbol\varepsilon$ that was added, given the noisy image $\mathbf{x}_t$ and the step $t$. The loss is simply $\|\boldsymbol\varepsilon - \boldsymbol\varepsilon_\theta(\mathbf{x}_t, t)\|^2$.
- **Generation:** start from pure noise and repeatedly subtract the predicted noise, step by step, until a clean image emerges.

@fig f31_diffusion | Gradually adding noise to an image. A diffusion model learns to run this film backwards.

Diffusion training is stable (just regression on noise), covers the data distribution well (no mode collapse) and produces superb quality, at the cost of many network evaluations per sample (faster samplers like DDIM and distillation cut this to a few steps).

### Latent diffusion and text-to-image

Running diffusion on full-resolution pixels is expensive. **Latent diffusion** (the basis of **Stable Diffusion**) first compresses images with a VAE into a small latent tensor (e.g. 64×64×4 for a 512×512 image), runs the diffusion process in that latent space, then decodes. To condition on text, the denoiser **cross-attends** to embeddings from a text encoder (CLIP's or T5's).

**Classifier-free guidance** strengthens prompt-following: the model is trained sometimes with and sometimes without the text condition, and at sampling time the prediction is pushed away from the unconditional one: $\hat{\boldsymbol\varepsilon} = \boldsymbol\varepsilon_\text{uncond} + w\,(\boldsymbol\varepsilon_\text{cond}-\boldsymbol\varepsilon_\text{uncond})$, with guidance scale $w$ typically 5–10. Higher $w$ means closer to the prompt but less diverse.

@fig f31_latent_diffusion | Text-to-image with latent diffusion.

```python
from diffusers import StableDiffusionPipeline
pipe = StableDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-2-1", torch_dtype=torch.float16).to("cuda")
image = pipe("a cute robot sledding down a mountain-shaped loss curve, cartoon style",
             num_inference_steps=30, guidance_scale=7.5).images[0]
```

## Comparing generative families

@fig f31_gen_compare | Strengths and weaknesses of the main generative model families.

All of these learn (implicitly or explicitly) the data distribution $p(\mathbf{x})$, the generative goal introduced back in Chapter 12. Large language models are generative too: **autoregressive** models that factor $p(\mathbf{x})$ into next-token probabilities. Increasingly the families mix: diffusion transformers, autoregressive image tokens, and multimodal LLMs that read and produce text, images and audio in one model.

!!! pitfall "Generative AI responsibilities"
    Image and voice generators can create convincing fakes of real people, infringe copyrighted styles and content, and amplify biases in training data. Responsible use includes consent, watermarking/provenance (e.g. content credentials), careful dataset curation and safety filters.

!!! fun "The GAN Olympics"
    The forger paints a fake Mona Lisa. The detective says "fake: her smile is wrong". The forger fixes the smile. The detective says "fake: there are three hands". The forger fixes the hands. Ten thousand rounds later, the forger has painted the most realistic Mona Lisa ever, and it's always the same one. That's mode collapse.

!!! summary
    - **ViT:** images → patches → linear embeddings + positions → transformer encoder.
    - **CLIP:** contrastive training of image and text encoders into a shared space; zero-shot classification and cross-modal search; OpenCLIP is an open reproduction.
    - **BLIP-2:** a trainable Q-Former bridges a frozen vision encoder and a frozen LLM for captioning and visual chat.
    - **Autoencoders** compress and reconstruct (undercomplete, denoising, sparse); uses include features, denoising and anomaly detection.
    - **VAEs** encode distributions, regularise with KL to N(0, I), use the **reparameterisation trick**, and can sample new data (often blurry).
    - **GANs**: generator vs discriminator minimax; sharp samples; unstable, mode collapse; DCGAN, WGAN, StyleGAN.
    - **Diffusion**: learn to reverse a noising process by predicting noise; **latent diffusion** + text cross-attention + **classifier-free guidance** power modern text-to-image models.

!!! check
    1. How many tokens does a ViT with 16×16 patches see for a 224×224 image (excluding CLS)? <span class="ans">Answer: (224/16)² = 196.</span>
    2. How does CLIP classify an image into classes it was never explicitly trained on? <span class="ans">Answer: by comparing the image embedding with embeddings of text prompts describing each class.</span>
    3. Why can't you sample new data from a plain autoencoder? <span class="ans">Answer: its latent space has gaps; random points don't decode to valid data. VAEs regularise the latent space to fix this.</span>
    4. What is mode collapse? <span class="ans">Answer: a GAN generator producing only a few kinds of outputs that fool the discriminator, losing diversity.</span>
    5. What does a diffusion model's network predict during training? <span class="ans">Answer: the noise that was added to a noisy input at a given time step.</span>

!!! interview
    - *"Explain CLIP."* Dual encoders, contrastive loss over in-batch pairs, shared space, zero-shot use.
    - *"VAE vs GAN vs diffusion?"* Likelihood-based and smooth vs adversarial and sharp vs denoising with best quality but slower sampling.
    - *"What is the reparameterisation trick?"* z = μ + σ·ε makes sampling differentiable for backprop.

!!! source
    Based on Alammar & Grootendorst Chapter 9 (transformers for vision, multimodal embedding models, CLIP and how it generates multimodal embeddings, OpenCLIP, making text-generation models multimodal with BLIP-2, preprocessing multimodal inputs, image captioning, multimodal chat-based prompting); Géron's published 2nd edition, Chapter 17 (autoencoders, variational autoencoders, GANs, StyleGAN); the original diffusion papers (Ho et al. 2020; Rombach et al. 2022); CampusX *100 Days of Deep Learning* (autoencoders and GAN introductions); and Stanford CS229's treatment of EM and the ELBO for the VAE loss.
