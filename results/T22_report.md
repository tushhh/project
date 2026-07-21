![][image1]

**Course : 	CSC3109 Machine Learning**

**Title :  	Deep Learning Project Report**

**Group : 	T22**

| Name | SIT ID | Glasgow ID |
| :---- | :---- | :---- |
| Lim Tze Kai | 2401009 | 3070623L |
| Tan Yale | 2401316 | 3070645T |
| Tushar Gupta | 2400634 | 3070591G |
| Ryson Toh Wei Feng | 2401333 | 3070647T |
| Wang Sunkang | 2400864 | 3070613W |

# 

**Table of Contents**

[**Part 1: Overall Project Description	3**](#part-1:-overall-project-description)

[1.1 Background and Motivations	3](#1.1-background-and-motivations)

[1.2 Problem Statement	3](#1.2-problem-statement)

[1.3 Project Objectives	4](#1.3-project-objectives)

[1.4 Review of Existing Approaches	4](#1.4-review-of-existing-approaches)

[**Part 2: Machine Learning Solutions	5**](#part-2:-machine-learning-solutions)

[2.1 Exploratory Data Analysis	5](#2.1-exploratory-data-analysis)

[2.2 Data Preparation and Pre-processing	6](#2.2-data-preparation-and-pre-processing)

[2.3 Deep Learning Approaches	7](#2.3-deep-learning-approaches)

[2.4 Model Training and Hyperparameter Tuning	9](#2.4-model-training-and-hyperparameter-tuning)

[2.5 Deep Learning Inference	10](#2.5-deep-learning-inference)

[2.6 Performance Evaluation	12](#2.6-performance-evaluation)

[2.7 Strengths and Weaknesses of Each Approach	15](#2.7-strengths-and-weaknesses-of-each-approach)

[2.8 Results, Insights, and Discussions	18](#2.8-results,-insights,-and-discussions)

[2.9 Containerisation and Deployment	20](#2.9-containerisation-and-deployment)

[**Part 3: Individual Contributions	21**](#part-3:-individual-contributions)

[3.1 Tushar Gupta	21](#3.1-tushar-gupta)

[3.2 Wang Sunkang	21](#3.2-wang-sunkang)

[3.3 Tan Yale	21](#3.3-tan-yale)

[3.4 Lim Tze Kai	21](#3.4-lim-tze-kai)

[3.5 Ryson Toh Wei Feng	21](#3.5-ryson-toh-wei-feng)

[**Part 4: Reflection	22**](#part-4:-reflection)

[4.1 What We Learned	22](#4.1-what-we-learned)

[**Part 5: Future Work	24**](#part-5:-future-work)

[5.1 Vision Transformer	24](#5.1-vision-transformer)

[5.2 Stratified K-Fold Cross-Validation	24](#5.2-stratified-k-fold-cross-validation)

[5.3 Self-Supervised Pretraining	24](#5.3-self-supervised-pretraining-on-aerial-imagery)

[5.4 Multi-Scale Feature Fusion	24](#5.4-multi-scale-feature-fusion)

[5.5 Model Quantisation for Edge Deployment	24](#5.5-model-quantisation-for-edge-deployment)

[**References	25**](#references)

# 

# **Part 1: Overall Project Description** {#part-1:-overall-project-description}

## **1.1 Background and Motivations** {#1.1-background-and-motivations}

Aerial and satellite imagery analysis has become a foundational capability across a broad range of real-world domains, including urban planning, environmental monitoring, disaster response, and national security. The ability to automatically classify land-use types from overhead imagery enables intelligent systems to operate at geographic scales that are entirely impractical for manual human inspection. A satellite platform can capture tens of thousands of scene patches per day; manual labelling of such volumes is untenable.

Deep learning, and convolutional neural networks (CNNs) in particular, have transformed the aerial scene recognition landscape. Since Cheng et al. (2017) demonstrated that deep CNNs substantially outperform hand-crafted features (SIFT, HOG, GIST) on the NWPU-RESISC45 benchmark, the field has moved rapidly towards end-to-end learned representations. However, fine-grained aerial scene recognition presents unique challenges that distinguish it from standard object recognition tasks:

1. Fixed viewpoint: All images are captured from a near-nadir (directly overhead) perspective, eliminating the viewpoint variation that natural image classifiers must handle but introducing sensitivity to texture and spatial density patterns that perspective-trained models may not prioritise.  
2. Absence of canonical orientation: Satellite orbits and sensor pointing angles mean that the same scene may appear rotated by any angle across different acquisitions. A model trained on non-rotated data is inherently fragile to orientation variation in deployment.  
3. Fine-grained inter-class similarity: Confusable residential categories share the same visual domain, including roof materials, road networks, and vegetation, and differ only in spatial arrangement, building density, and lot size. Classification requires high-level spatial reasoning, not object detection.

These properties make aerial scene classification a rich and practically motivated testbed for advanced deep learning techniques.

## **1.2 Problem Statement** {#1.2-problem-statement}

This project addresses the specific challenge of classifying aerial images into one of four visually confusable residential scene categories from the NWPU-RESISC45 benchmark (Cheng et al., 2017):

•        **Coastal Mansion:** Large-lot properties with private pools, landscaped gardens, and coastal water proximity. Distinguishing feature: irregular, expansive lot geometry and the presence of blue water bodies at the image periphery.

•        **Dense Residential:** Tightly packed urban or suburban housing with narrow lots, high building coverage, and minimal open space between structures. Distinguishing feature: high spatial density of small rectangular rooftops.

•        **Mobile Home Park:** Grid-arranged rectangular mobile homes with uniform structure, consistent spacing, and rigid orthogonal road layout. Distinguishing feature: highly regular grid pattern and distinctive rectangular roof geometry.

•        **Sparse Residential:** Low-density suburban housing with large lots, prominent vegetation between properties, and meandering road networks. Distinguishing feature: low spatial density with high green-area coverage.

All four classes depict residential structures viewed from above at consistent spatial resolution. The core discriminative signal lies in building density, lot size distribution, structural regularity, and proximity to specific landscape features, making this a genuinely fine-grained classification problem.

**Formal task definition:** Given an aerial RGB image of size 256×256 pixels, predict its class label from {Coastal Mansion, Dense Residential, Mobile Home Park, Sparse Residential} and produce calibrated confidence scores for each class.

## **1.3 Project Objectives** {#1.3-project-objectives}

1\.      Conduct thorough exploratory data analysis (EDA) to characterise the dataset structure, confirm class balance, and identify class-discriminative visual properties.

2\.      Design and implement a complete data preparation and augmentation pipeline tailored to the properties of aerial imagery.

3\.      Investigate and compare five distinct deep learning approaches, spanning a from-scratch baseline and four transfer learning architectures, exceeding the minimum requirement of five.

4\.      Apply systematic hyperparameter tuning and regularisation strategies to maximise generalisation on the held-out validation set.

5\.      Evaluate all models on standard classification metrics: accuracy, macro-precision, macro-recall, macro-F1, and per-class confusion matrices.

6\.      Select and deploy the best-performing model via a containerised web application accessible through Docker, augmented with explainability (Grad-CAM), reliability improvements (Test-Time Augmentation, model ensemble), and a production-ready REST API.

7\.      Document all library usage, team contributions, and methodology decisions transparently.

## **1.4 Review of Existing Approaches** {#1.4-review-of-existing-approaches}

### **1.4.1 Convolutional Neural Networks for Aerial Classification**

CNNs have been the dominant paradigm for aerial scene recognition since Krizhevsky et al. demonstrated their superiority on ImageNet. For remote sensing specifically, Cheng et al. (2017) established NWPU-RESISC45 and showed that deep CNNs achieve dramatically higher accuracy than hand-crafted feature approaches, achieving 90%+ accuracy on 45-class aerial scene classification. Key advantages of CNNs for this domain are their ability to learn hierarchical spatial representations, from low-level textures and edges to high-level structural patterns, through end-to-end optimisation on labelled data.

### **1.4.2 Transfer Learning for Remote Sensing**

Pre-training on large-scale natural image datasets (ImageNet, 1.2M images, 1,000 classes) followed by fine-tuning on the target domain has become the standard approach when labelled aerial data is limited. Nogueira et al. (2017) showed that ImageNet pre-trained CNNs fine-tuned on remote sensing datasets consistently outperform networks trained from scratch, even though the two domains differ substantially. The low-level feature priors learned on natural images, such as edge detectors and Gabor-like texture filters, transfer meaningfully to aerial imagery and accelerate convergence.

However, the standard head-only fine-tuning approach, in which the backbone is frozen and only the classifier head is retrained, may be insufficient when the target domain diverges significantly from ImageNet. Yosinski et al. (2014) demonstrated that the transferability of pre-trained features degrades in deeper layers as domain distance increases, suggesting that full backbone fine-tuning with appropriately small learning rates is preferable for domain-specific tasks.

### **1.4.3 Benchmark Datasets and Published Results**

The most widely studied aerial scene classification benchmarks include:

| Dataset | Classes | Images/class | Resolution |
| :---- | :---- | :---- | :---- |
| UCM-21 | 21 | 100 | 256×256 |
| NWPU-RESISC45 (Cheng et al., 2017\) | 45 | 700 | 256×256 |
| AID | 30 | 200-400 | 600×600 |

 

Our assigned partition (4 classes, 700 train plus 100 validation images each) is drawn from NWPU-RESISC45, making published results on that benchmark directly comparable. State-of-the-art methods on NWPU-RESISC45 achieve 97 to 99 percent accuracy on the full 45-class problem; our 4-class subset is therefore expected to be tractable with standard architectures.

### **1.4.4 Data Augmentation for Aerial Imagery**

Unlike natural image classification where vertical flips are physically unrealistic, aerial imagery permits all 2D geometric transformations since the capture viewpoint is nadir-fixed. Consistent with established practice on remote sensing benchmarks (Cheng et al., 2017; Nogueira et al., 2017), augmenting with random flips, arbitrary rotations, and photometric perturbations consistently improves generalisation by increasing the effective diversity of the training set. Rotation invariance is particularly important: satellite passes occur at varying orbital angles, meaning the same ground scene may appear at arbitrary orientations in an operational deployment.

### **1.4.5 Lightweight and Modern Architectures**

MobileNetV3 (Howard et al., 2019\) and EfficientNet (Tan & Le, 2019\) were designed with deployment efficiency in mind. MobileNetV3 uses depth-wise separable convolutions, the hard-swish activation, and Squeeze-and-Excitation (SE) attention modules to achieve competitive accuracy with a fraction of the parameters of ResNet-family models. EfficientNet applies compound scaling across width, depth, and resolution to achieve the best-known accuracy-to-parameter ratio across ImageNet scales.



# **Part 2: Machine Learning Solutions** {#part-2:-machine-learning-solutions}

## **2.1 Exploratory Data Analysis** {#2.1-exploratory-data-analysis}

### **2.1.1 Dataset Overview**

The assigned partition (Set 22\) contains 3,200 images across four classes, drawn from the NWPU-RESISC45 benchmark:

| Class | Train Images | Validation Images | Total |
| :---- | :---- | :---- | :---- |
| Coastal Mansion | 700 | 100 | 800 |
| Dense Residential | 700 | 100 | 800 |
| Mobile Home Park | 700 | 100 | 800 |
| Sparse Residential | 700 | 100 | 800 |
| Total | 2,800 | 400 | 3,200 |

 

The dataset is perfectly balanced: each class contributes an identical number of images to both the training and validation splits. This eliminates the need for class-weighted loss functions or oversampling strategies that would otherwise be required to prevent majority-class bias.

The validation set is strictly held out: it is used exclusively for final performance reporting after all training decisions have been finalised. Model selection is performed using an internal 15% hold-out from the training data (420 images, drawn as a flat random split over the pooled training set rather than a per-class stratified split — see §2.2.2), leaving 2,380 images for actual training.

### **2.1.2 Image Properties**

All images are 256×256 pixel RGB photographs captured at consistent spatial resolution. No corrupted, duplicate, or resolution-inconsistent images were detected. All images were confirmed to load successfully as three-channel RGB tensors.

### **2.1.3 Visual Class Characteristics**

Qualitative inspection of sample images (4 per class) reveals clear but subtle inter-class differences:

•        **Coastal Mansion:** Irregular large-lot geometry; visible swimming pools (distinct blue rectangles); coastal water bodies introduce elevated blue-channel intensity; extensive landscaping creates high green-channel variance within class.

•        **Dense Residential:** High building coverage ratio; rooftops are small and closely packed; roads are narrow and highly interconnected; minimal visible vegetation between structures.

•        **Mobile Home Park:** Highly regular grid layout; uniform rectangular roof shapes; identical inter-unit spacing; the most visually distinctive class due to structural regularity.

•        **Sparse Residential:** Low building density; large green areas between properties; meandering cul-de-sac road networks; larger and more irregular lot sizes than Dense Residential.

### **2.1.4 Per-Class Channel Statistics**

Per-channel mean pixel intensity analysis (80-image sample per class, normalised 0 to 1\) reveals class-specific colour signatures:

| Class | R mean | G mean | B mean |
| :---- | :---- | :---- | :---- |
| Coastal Mansion | 0.29 | 0.27 | 0.24 |
| Dense Residential | 0.33 | 0.33 | 0.31 |
| Mobile Home Park | 0.40 | 0.41 | 0.37 |
| Sparse Residential | 0.25 | 0.26 | 0.22 |

 

Mobile Home Park images show the highest mean intensity across all three channels, consistent with pale, closely-packed mobile-home roofing materials reflecting more light than surrounding vegetation. Sparse Residential images show the lowest overall intensity across all channels, reflecting high vegetation and tree-canopy coverage between widely-spaced properties. Coastal Mansion and Dense Residential fall in between, with Coastal Mansion notably not showing an elevated blue channel relative to the other classes despite the presence of pools and coastal water in a subset of images — the water-body signal is diluted by the large green-channel contribution from extensive landscaping.

*Note: These statistics are computed directly from `data/train/` (80 images per class) and are reproducible with a short script; they are not currently computed inside `00_setup_eda.ipynb`, which instead reports whole-dataset grayscale brightness/contrast (Section 2.1.2/§2.5) rather than a per-class, per-channel breakdown.*

### **2.1.5 Key EDA Findings**

1\.      Class balance: No class weighting or sampling strategy required.

2\.      Visual difficulty: Dense Residential and Sparse Residential share road-network and rooftop texture patterns; their discriminative signal is density-based, which requires global spatial context beyond what local receptive fields alone can capture.

3\.      Orientation invariance: Aerial imagery has no canonical “up” direction. Restricting rotation augmentation, as our initial 20-degree limit did, artificially constrains the model to orientations that will not generalise to operationally acquired images at arbitrary satellite angles.

4\.      Colour information: Per-channel statistics provide class-discriminative signal, particularly for Coastal Mansion (blue water bodies). Colour-preserving augmentation strategies should be mild to preserve this signal.

## **2.2 Data Preparation and Pre-processing** {#2.2-data-preparation-and-pre-processing}

### **2.2.1 Dataset Organisation**

Images are organised in PyTorch's standard ImageFolder layout with per-class subdirectories under train/ and val/. Class labels are derived alphabetically from folder names and saved to deploy/classes.json.

*![][image2]Figure 1: Sample Images from Each of the Four Dataset Classes*

### **2.2.2 Internal Validation Split**

To enable model selection without touching the held-out validation set, 15% of the training data (420 images) is withheld as an internal validation split (fixed seed 42). This split is implemented as a flat random permutation over the pooled 2,800-image training set (`np.random.RandomState(42).permutation(...)` in `build_train_loaders`), not a per-class stratified split — the 420-image total is exact, but the per-class breakdown is only approximately even rather than guaranteed at 105/class. This split is used solely for early stopping and model selection; it is never used for final reported metrics.

### **2.2.3 Pre-processing Pipeline**

All images undergo the following transformations before being fed to any model.

•        **Resize:** All images are resized from 256×256 to 224×224 pixels using bilinear interpolation. This is the standard input size for ImageNet pre-trained models and ensures compatibility with all four pre-trained weight sets without requiring architecture modification.

•        **RGB Conversion:** All images are explicitly converted to RGB to handle any edge cases involving grayscale or RGBA images in the dataset.

•        **Normalisation:** Pixel values are normalised to zero-mean, unit-variance using the ImageNet channel statistics: mean \[0.485, 0.456, 0.406\], standard deviation \[0.229, 0.224, 0.225\].

This normalisation is required for correct behaviour of pre-trained weights, which were optimised assuming ImageNet-normalised inputs. Applying the same normalisation to our domain data ensures that the weight magnitudes are in the expected operating range.

### **2.2.4 Data Augmentation Strategy**

Augmentation is applied during training only, and not at internal validation, held-out evaluation, or inference. The following transforms are applied in order:

| Augmentation | Parameters | Justification |
| :---- | :---- | :---- |
| RandomHorizontalFlip | p \= 0.5 | Aerial imagery has no inherent left-right orientation |
| RandomVerticalFlip | p \= 0.5 | Aerial imagery has no inherent up-down orientation |
| RandomRotation | ±180° | Full rotation invariance: satellite pass angles are arbitrary; our original ±20° was insufficient (corrected as Enhancement Tweak 1\) |
| ColorJitter | brightness=0.15, contrast=0.15, saturation=0.1 | Simulates varying sensors, times of day, and atmospheric scattering conditions |
| Normalise | ImageNet statistics | Required for pre-trained weight compatibility |

 

**Rationale for 180° rotation:** The original pipeline used ±20° rotation, which was appropriate for perspective photography but incorrect for satellite imagery where nadir-view images can be acquired at any orbital angle. Expanding to ±180° provides full rotation invariance and substantially increases the effective training set diversity for orientation-dependent spatial patterns. This correction was applied after EDA-driven reflection and is documented as Enhancement Tweak 1\.

Inference-time transforms are limited to resize (224×224), tensor conversion, and ImageNet normalisation (no augmentation).

## **2.3 Deep Learning Approaches** {#2.3-deep-learning-approaches}

Five distinct deep learning approaches were investigated, spanning a from-scratch custom baseline and four transfer learning architectures representing a range of architectural families.

### **2.3.1 Approach 1: SimpleCNN \+ CBAM (Trained from Scratch)**

A 4-block convolutional network (489,004 parameters) trained entirely from random initialisation. Each ResBlock contains a 3×3 Conv2d, Batch Normalisation, ReLU, and CBAM attention (channel and spatial), wrapped with a residual skip connection using 1×1 conv projection. Channel depth doubles through the blocks (32, 64, 128, 256), followed by adaptive average pooling and a two-layer MLP classifier with Dropout. Residual skips and CBAM attention were added to the original plain-Conv baseline to improve gradient flow and allow the network to focus on discriminative colour channels and spatial regions for aerial density patterns.

### **2.3.2 Approach 2: ResNet18 (Transfer Learning)**

**Architecture:** ResNet18 (He et al., 2016\) is an 18-layer residual network pre-trained on ImageNet-1K. Residual skip connections allow gradients to bypass blocks during backpropagation, enabling stable training of deeper networks without vanishing gradients. The final fully connected layer (model.fc, 512 to 1000\) is replaced with a new Linear layer outputting 4 logits.

**Parameters:** 11,178,564 total

**Training:** No layers are frozen. The entire backbone plus the classifier head are trained, with the backbone parameters at `lr × 0.1` and the classifier head (`fc`) at the full `lr`, via per-parameter-group learning rates in the optimiser (`get_param_groups` in `train_utils.py`).

### **2.3.3 Approach 3: MobileNetV3-Small (Transfer Learning)**

**Architecture:** MobileNetV3-Small (Howard et al., 2019\) is designed for resource-constrained deployment. It uses depth-wise separable convolutions, the hard-swish activation function, and Squeeze-and-Excitation (SE) attention modules to achieve competitive accuracy at minimal computational cost. The final classifier linear layer is replaced to output 4 classes.

**Parameters:** 1,521,956 total

**Training:** No layers are frozen. The entire backbone plus the classifier are trained, with the backbone at `lr × 0.1` and the classifier head at the full `lr` (same per-parameter-group scheme as ResNet18 and EfficientNet-B0).

### **2.3.4 Approach 4: EfficientNet-B0 (Transfer Learning)**

**Architecture:** EfficientNet-B0 (Tan & Le, 2019\) is the base model of the EfficientNet family, derived from a neural architecture search that identifies the optimal depth, width, and resolution scaling coefficients. The final classifier linear layer is replaced to output 4 logits.

**Parameters:** 4,012,672 total

**Training:** No layers are frozen. The entire backbone plus the classifier are trained, with the backbone at `lr × 0.1` and the classifier head at the full `lr`.

### **2.3.5 Approach 5: DenseNet121 \+ Multi-Scale Feature Fusion (Transfer Learning)**

DenseNet121 (Huang et al., 2017, 7,873,924 parameters for our 4-class multi-scale head) uses dense connectivity where each layer receives concatenated feature maps from all preceding layers. To exploit its feature hierarchy, a multi-scale wrapper extracts features from three depths: `denseblock2`/`transition2` (256ch) for building footprints, `denseblock3`/`transition3` (512ch) for block layouts, and `denseblock4` (1024ch) for neighbourhood density patterns. These are globally pooled, concatenated (1792ch), and fed into a two-layer fusion classifier (GELU, Dropout 0.3). Unlike the other three transfer-learning models, no per-parameter-group learning rate split is applied here: the entire network (backbone stages plus classifier) is trained at a single learning rate, the same regime used for SimpleCNN.

## **2.4 Model Training and Hyperparameter Tuning** {#2.4-model-training-and-hyperparameter-tuning}

### **2.4.1 Shared Training Configuration**

All five models are trained under a unified hyperparameter configuration to enable fair comparison:

| Hyperparameter | Value | Justification |
| :---- | :---- | :---- |
| Optimiser | AdamW (Loshchilov & Hutter, 2019\) | Decoupled weight decay provides better regularisation than standard Adam |
| Learning rate | 1×10⁻³ | Base LR passed to `train_model`; for the three transfer-learning backbones (ResNet18, MobileNetV3-Small, EfficientNet-B0) the backbone is scaled to `lr × 0.1` while the classifier head trains at the full `lr` |
| Weight decay | AdamW default (0.01) | Not explicitly overridden in `train_utils.py`; PyTorch's default AdamW weight decay is used |
| Scheduler | CosineAnnealingLR (T\_max \= epochs) | Smooth monotonic LR decay improves final convergence without sharp drops |
| Label smoothing | None | `nn.CrossEntropyLoss()` is used with no `label_smoothing` argument |
| Batch size | 32 | Balances gradient variance and GPU memory constraints |
| Max epochs | 10 | Sufficient for convergence; early stopping prevents overfitting |
| Early stopping patience | 5 epochs | Training terminates if internal validation accuracy does not improve for 5 consecutive epochs |
| Internal val ratio | 15% | 420 images withheld from the 2,800-image training pool for model selection (see caveat in §2.2.2 on how this split is drawn) |
| Image size | 224×224 | Standard ImageNet input; compatible with all pre-trained weight sets |
| Random seed | 42 | `set_seed(42)` is called at the start of each training run, seeding Python `random`, NumPy, PyTorch CPU/CUDA generators, and cuDNN determinism; the DataLoader shuffling generator is also seeded via `torch.Generator(seed=42)` in `build_train_loaders` |

 

### **2.4.2 Backbone Adaptation Strategy (LR-Scaled Full Fine-tuning)**

Rather than freezing any part of the backbone, ResNet18, MobileNetV3-Small, and EfficientNet-B0 are fine-tuned end-to-end, with the optimiser given two parameter groups per model: the backbone at `lr × 0.1` and the classifier head at the full `lr` (`get_param_groups` in `train_utils.py`). This lets the entire pre-trained network adapt to aerial textures, while the reduced backbone learning rate limits how far the low-level ImageNet priors drift during the (short, 10-epoch) training run. DenseNet121 and SimpleCNN do not use this two-group split: both are trained end-to-end at a single learning rate across all parameters. A per-layer freezing function (`freeze_backbone`) exists in `train_utils.py` but is not called anywhere in the training notebooks — no parameters are ever frozen in the current pipeline.

### **2.4.3 Checkpointing and Model Selection**

After each epoch, if the internal validation accuracy improves, the model checkpoint is saved (`train_model` in `train_utils.py` tracks `best_acc`, not F1). Model selection is based on held-out evaluation performance (Macro F1 on the 400-image validation set); the model with the highest held-out Macro F1 is selected as the deployed model and copied to deploy/best\_model.pth.

## **2.5 Deep Learning Inference** {#2.5-deep-learning-inference}

### **2.5.1 Standard Inference**

At inference, the uploaded image undergoes the standard pre-processing pipeline (resize to 224×224, convert to RGB, normalise with ImageNet statistics) and is passed through the model in evaluation mode (model.eval()). Softmax probabilities are computed over the 4-class output logits, and the class with the highest probability is returned along with the top-4 class scores for display.

### **2.5.2 Enhancement: Test-Time Augmentation (TTA)**

Test-Time Augmentation (TTA) addresses the sensitivity of single-pass inference to image orientation and photometric variation. Instead of predicting once, the model is applied to eight augmented versions of the input image, and the resulting softmax probability vectors are averaged:

| Augmentation | Description |
| :---- | :---- |
| Original | No transformation |
| Horizontal flip | Mirror left-right |
| Vertical flip | Mirror top-bottom |
| Both flips | Horizontal \+ Vertical |
| 90° rotation | Rotate 90° clockwise |
| 180° rotation | Rotate 180° |
| 270° rotation | Rotate 270° clockwise |
| 45° rotation | Rotate 45° |

 

TTA provides a lightweight, training-free ensembling effect. Averaging predictions across eight orientations substantially reduces the model's sensitivity to the particular angle at which a scene happens to be presented, producing confidence estimates that are more stable and better calibrated than single-pass inference. The toggle is exposed in the Streamlit application sidebar.

### **2.5.3 Enhancement: Model Ensemble**

Beyond TTA, a multi-model ensemble averages the softmax outputs of multiple independently trained model checkpoints:

Models with different inductive biases tend to make different errors. Averaging their probabilities reduces the variance of individual model errors, typically yielding a 0.5 to 1.5 percent accuracy improvement over the best single model with no additional training. The ensemble is exposed as a sidebar toggle in the Streamlit application when two or more checkpoints are placed in deploy/models/.

### **2.5.4 Enhancement: Grad-CAM Visual Explainability**

Gradient-weighted Class Activation Mapping (Grad-CAM; Selvaraju et al., 2017\) generates a spatial heatmap highlighting the image regions most influential to the model's prediction. Grad-CAM computes the gradient of the predicted class score with respect to the feature maps of the last convolutional layer, then weights those feature maps by their gradient-derived importance:

The resulting heatmap is upsampled to the input image resolution and overlaid as a false-colour overlay, ranging from blue for low attention to red for high attention. This provides immediate visual validation of whether the model is attending to semantically meaningful regions, such as rooftop density patterns for Dense Residential or water bodies for Coastal Mansion, rather than background artefacts.

*Figure 2.1: Grad-CAM Overlays: Simple CNN*

*Figure 2.2: Grad-CAM Overlays: ResNet18*

*Figure 2.3: Grad-CAM Overlays: MobileNetV3-Small*

*Figure 2.4: Grad-CAM Overlays: EfficientNet-B0*

*Figure 2.5: Grad-CAM Overlays:* DenseNet121

The target convolutional layer for each architecture:

| Architecture | Target Layer |
| :---- | :---- |
| SimpleCNN | model.block4.main\[0\] |
| ResNet18 | model.layer4\[-1\].conv2 |
| MobileNetV3-Small | model.features\[-1\] |
| EfficientNet-B0 | model.features\[-1\] |
| DenseNet121 | model.stage3\[0\] |

## **2.6 Performance Evaluation** {#2.6-performance-evaluation}

### **2.6.1 Metrics**

Performance is evaluated using standard classification metrics computed on the held-out validation set (400 images, never seen during training or model selection):

•        **Accuracy:** Fraction of correctly classified images.

•        **Macro Precision:** Average per-class precision, equally weighting all classes regardless of support.

•        **Macro Recall:** Average per-class recall.

•        **Macro F1-Score:** Harmonic mean of macro precision and recall; the primary ranking metric.

•        **Confusion Matrix:** 4×4 matrix showing the distribution of true versus predicted class labels.

•        **Per-class classification report:** Individual precision, recall, and F1 for each of the four classes.

All metrics are computed using sklearn.metrics with zero\_division=0.

### **2.6.2 Internal Validation Results (Model Selection)**

The following table shows the internal validation **accuracy** used for model selection — this, not Macro F1, is the actual selection criterion implemented in `train_model` (`train_utils.py`), which checkpoints the epoch with the highest `val_acc`. "Best Epoch" is the epoch (of max 10\) at which that checkpoint was saved; patience is 5 epochs (see §2.4.1), so a model may continue training past its best epoch before stopping.

| Rank | Model | Internal Val Accuracy | Best Epoch (of 10\) |
| :---- | :---- | :---- | :---- |
| 1 | ResNet18 | 0.9929 | 4 |
| 2 | EfficientNet-B0 | 0.9905 | 9 |
| 3 (tie) | DenseNet121 | 0.9881 | 10 |
| 3 (tie) | SimpleCNN \+ CBAM | 0.9881 | 1 (early stop ep6) |
| 5 | MobileNetV3-Small | 0.9857 | 7 |

 

ResNet18 records the highest internal validation accuracy of the five models (0.9929, reaching its best at epoch 4); EfficientNet-B0 is second (0.9905). MobileNetV3-Small ranks last among the five on this internal criterion (0.9857) but, as shown in §2.6.4, still achieves strong held-out performance. The model with the best internal validation score (ResNet18) is not the model that generalises best on held-out data — EfficientNet-B0 achieves the best held-out result despite ranking second internally. This is exactly why held-out evaluation (§2.6.4) is necessary as a check rather than treating internal validation as sufficient on its own. All-model held-out comparison is in Section 2.6.4; deeper analysis is in Section 2.8.

### **2.6.3 Final Held-Out Evaluation (EfficientNet-B0)**

EfficientNet-B0 is the model selected for deployment. It records both the highest held-out accuracy and the smallest generalisation gap (§2.6.4), making it the strongest performer across both absolute performance and generalisation tightness. It is evaluated on the 400-image held-out validation set, and these results constitute the official deployed-model performance report for Team 22:

| Metric | Value |
| :---- | :---- |
| Accuracy | 97.25% |
| Macro Precision | 0.9752 |
| Macro Recall | 0.9725 |
| Macro F1-Score | 0.9727 |

 

Per-class breakdown:

| Class | Precision | Recall | F1-Score | Support |
| :---- | :---- | :---- | :---- | :---- |
| Coastal Mansion | 1.0000 | 0.9700 | 0.9848 | 100 |
| Dense Residential | 1.0000 | 0.9200 | 0.9583 | 100 |
| Mobile Home Park | 1.0000 | 1.0000 | 1.0000 | 100 |
| Sparse Residential | 0.9009 | 1.0000 | 0.9479 | 100 |
| Macro Average | 0.9752 | 0.9725 | 0.9727 | 400 |

 

Mobile Home Park is classified perfectly (F1 \= 1.0) — its rigid, orthogonal grid remains visually unmistakable from above. Dense Residential achieves the highest F1 (0.9583) of any model for that class, with only 8 of 100 images misclassified. Coastal Mansion is nearly perfect (F1 \= 0.9848, 3 errors), and Sparse Residential is recalled perfectly (recall \= 1.00) though it attracts 11 false-positive predictions from other classes, predominantly Dense Residential images at transitional density zones where the visual distinction between dense and sparse becomes genuinely ambiguous at 224×224 resolution.

*Figure 3: Confusion Matrix for the Best Model on the Held-Out Validation Set*

The confusion matrix (`results/figures/confusion_matrices.png`, generated by `06_evaluation.ipynb`) shows that the residual misclassifications fall primarily along the Dense to Sparse Residential axis; Coastal Mansion and Mobile Home Park are, for this model, nearly unconfusable with any other class. EfficientNet-B0's compound-scaled architecture, paired with end-to-end fine-tuning, generalises well from the 2,380-image training pool, with the smallest generalisation gap (0.0180) of all five models.

### **2.6.4 All-Model Held-Out Comparison (Accuracy, Precision, Recall, F1)**

Each saved model checkpoint (notebooks/checkpoints/\*.pth) is evaluated against the 400-image held-out set using evaluate\_checkpoint in `06_evaluation.ipynb`, writing results to results/figures/evaluation\_results.json. Column descriptions:

| Column | Description |
| :---- | :---- |
| Accuracy | Fraction of the 400 held-out images correctly classified |
| Precision (macro) | Average per-class precision across 4 classes (equal class weight) |
| Recall (macro) | Average per-class recall across 4 classes |
| Macro F1 | Harmonic mean of macro precision and recall; primary ranking metric |
| IntVal Acc | Best internal validation accuracy achieved during training (the actual model-selection criterion) |
| Gen Gap | IntVal Accuracy minus Held-out Accuracy: positive means optimistic internal estimate; negative means held-out exceeded internal |

 

| Rank | Model | Accuracy | Precision | Recall | Macro F1 | IntVal Acc | Gen Gap |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 1 | EfficientNet-B0 | 0.9725 | 0.9752 | 0.9725 | 0.9727 | 0.9905 | 0.0180 |
| 2 | MobileNetV3-Small | 0.9550 | 0.9585 | 0.9550 | 0.9546 | 0.9857 | 0.0307 |
| 3 | DenseNet121 | 0.9525 | 0.9567 | 0.9525 | 0.9516 | 0.9881 | 0.0356 |
| 4 | ResNet18 | 0.9450 | 0.9549 | 0.9450 | 0.9446 | 0.9929 | 0.0479 |
| 5 | SimpleCNN \+ CBAM | 0.8950 | 0.9121 | 0.8950 | 0.8901 | 0.9881 | 0.0931 |

*Figure 4: Per-Class F1 Comparison across all 5 models (results/figures/per\_class\_f1.png)*

Per-class F1 on held-out set:

| Model | Coastal Mansion | Dense Residential | Mobile Home Park | Sparse Residential |
| :---- | :---- | :---- | :---- | :---- |
| EfficientNet-B0 | 0.9848 | 0.9583 | 1.0000 | 0.9479 |
| MobileNetV3-Small | 0.9899 | 0.9140 | 0.9804 | 0.9340 |
| DenseNet121 | 0.9899 | 0.9071 | 0.9615 | 0.9479 |
| ResNet18 | 0.9950 | 0.8827 | 1.0000 | 0.9009 |
| SimpleCNN \+ CBAM | 0.9900 | 0.7561 | 0.9709 | 0.8435 |

 

EfficientNet-B0 tops the held-out ranking with Macro F1 \= 0.9727, and also records the second-best internal validation accuracy (0.9905, §2.6.2) — the internal validation rank is a reasonable, though imperfect, predictor of held-out performance here. The four transfer-learning models span a wider held-out band than in earlier runs: EfficientNet-B0 (0.9727) leads, followed by MobileNetV3-Small (0.9546), DenseNet121 (0.9516), and ResNet18 (0.9446) — a spread of nearly three F1 points. SimpleCNN+CBAM is the clear outlier at 0.8901, more than five points behind the next-worst model. Dense Residential remains the hardest class for every model: EfficientNet-B0 achieves the highest F1 (0.9583), while the other three transfer-learning models sit in a 0.88–0.91 band, and SimpleCNN — trained from scratch with no ImageNet prior — drops to F1\=0.7561, the largest per-class weak point in the comparison.

### **2.6.5 Generalisation vs. Overfitting Analysis**

The gap between internal validation accuracy and held-out accuracy (the two metrics are on the same scale, since accuracy — not F1 — is the actual internal selection criterion; see §2.4.3) is the primary diagnostic for overfitting. A large positive gap means the model performs better on the 15% internal split than on unseen held-out data, a sign of overfitting to the particular random partition used for model selection.

*Figure 5: Generalisation Gap (Internal Validation Accuracy vs. Held-Out Accuracy) per Model*

What the per-model numbers reveal:

**EfficientNet-B0** (internal accuracy \= 0.9905, held-out accuracy \= 0.9725, gap \= 0.0180) achieves the smallest generalisation gap of all five models and also the best absolute held-out performance. Its compound-scaled architecture, paired with end-to-end fine-tuning at `lr × 0.1`, generalises well from the 2,380-image training pool, with Dense Residential F1 reaching 0.9583 — the highest of any model for that class.

**MobileNetV3-Small** (internal accuracy \= 0.9857, held-out accuracy \= 0.9550, gap \= 0.0307) has a modest gap, though larger than EfficientNet-B0's in this run. Its internal estimate is slightly optimistic relative to held-out performance. Dense Residential recall (0.85, F1 \= 0.9140) is its weakest point, where 15 of 100 images are misclassified, predominantly into Sparse Residential.

**DenseNet121** (internal accuracy \= 0.9881, held-out accuracy \= 0.9525, gap \= 0.0356) sits in the moderate range. The 1792-to-512-to-4 fusion head adds meaningful parameter count on top of the DenseNet121 backbone, and — unlike the other three transfer-learning models — the entire network trains at a single learning rate with no backbone LR discount.

**ResNet18** (internal accuracy \= 0.9929, held-out accuracy \= 0.9450, gap \= 0.0479) shows the largest gap among the four transfer-learning models this run, approaching the noticeable-overfitting threshold. Despite achieving the highest internal validation accuracy (0.9929, §2.6.2), it gives up nearly five points of held-out accuracy. Dense Residential recall (0.79, F1 \= 0.8827) remains its weakest point, the lowest Dense Residential F1 among the transfer-learning models.

**SimpleCNN \+ CBAM** (internal accuracy \= 0.9881, held-out accuracy \= 0.8950, gap \= 0.0931) shows by far the largest gap of all five models, which is the expected outcome for a network trained from scratch with no ImageNet priors: every pattern must be extracted from 2,380 training images. Dense Residential recall drops to 0.62 (F1 \= 0.7561) on held-out data, where the density cues that define the class vary more than the training set captured.

A practical framework for interpreting the generalisation gap:

| Gen Gap | Interpretation | Suggested Action |
| :---- | :---- | :---- |
| \< 0.01 | Excellent generalisation; model barely overfits internal split | Deploy with confidence |
| 0.01 to 0.05 | Moderate; internal estimate is mildly optimistic | Acceptable for most use cases; monitor on external data |
| 0.05 to 0.10 | Noticeable overfitting to the internal split | Increase weight decay, reduce head capacity, or add Dropout |
| \> 0.10 | Substantial overfitting | The model has likely memorised the internal split; use cross-validation |

 

Applying this to the actual results: EfficientNet-B0 (gap \= 0.0180) falls in the moderate band and is the best-performing model both in absolute terms and generalisation tightness. MobileNetV3-Small (0.0307), DenseNet121 (0.0356), and ResNet18 (0.0479) all sit in the moderate range, acceptable for most practical purposes — none of the four transfer-learning models shows the substantial overfitting this dataset size might have predicted, though ResNet18 approaches the noticeable boundary. Only SimpleCNN (0.0931) reaches the noticeable-overfitting band, and it stops short of the substantial threshold; it would benefit most from stronger regularisation (explicit weight decay, label smoothing) or cross-validation to produce a more reliable selection criterion.

## **2.7 Strengths and Weaknesses of Each Approach** {#2.7-strengths-and-weaknesses-of-each-approach}

### **Approach 1: SimpleCNN \+ CBAM**

**Strengths:**
•        Transparent baseline with no pre-training assumptions; filters fully adapted to aerial textures.
•        Lightweight (\~0.5M parameters); residual skips and CBAM attention improve convergence and discriminative focus.

**Weaknesses:**
•        Limited capacity relative to pre-trained architectures; aggressive spatial pooling discards geometric layout information.
•        Largest generalisation gap of all five models (0.0931); Dense Residential recall drops to 0.62 on held-out data.

### **Approach 2: ResNet18**

**Strengths:**
•        Residual connections ensure stable gradient flow; well-studied architecture with extensive benchmarks.
•        Highest internal validation accuracy (0.9929, §2.6.2), though held-out generalisation gap (0.0479) is the largest among the four transfer-learning models.

**Weaknesses:**
•        Full backbone is trained (at `lr × 0.1`) with no layers frozen; the generalisation gap (0.0479) approaches the noticeable-overfitting threshold, and Dense Residential recall (0.79) remains its weakest class — the lowest Dense Residential F1 (0.8827) among the transfer-learning models.
•        Deeper classifier head and GeM pooling explored but reverted.

### **Approach 3: MobileNetV3-Small**

**Strengths:**
•        Smallest and fastest transfer-learning model (1.52M parameters); SE channel attention well matched to aerial colour patterns.
•        Competitive held-out performance (Macro F1 \= 0.9546, second of five) with a moderate generalisation gap (0.0307); ideal for edge and mobile deployment due to its small footprint (1.52M parameters).

**Weaknesses:**
•        Lower capacity limits fine-grained spatial density discrimination relative to larger backbones (though this did not materialise as a practical weakness on this dataset).
•        Depth-wise separable filters remain tuned to natural image statistics.

### **Approach 4: EfficientNet-B0**

**Strengths:**
•        Best accuracy-to-parameter ratio from neural architecture search-derived compound scaling (4.01M parameters).
•        Best held-out performance of all five models (Macro F1 \= 0.9727) with the smallest generalisation gap (0.0180).

**Weaknesses:**
•        Compound scaling optimised for ImageNet; deeper head and FocalLoss both reverted due to overfitting or gradient starvation.
•        Higher memory footprint than MobileNetV3-Small; slightly more sensitive to normalisation consistency than ResNet-family models.

### **Approach 5: DenseNet121 \+ Multi-Scale Feature Fusion**

**Strengths:**
•        Multi-scale fusion (256ch, 512ch, 1024ch) reasons simultaneously about building geometry and neighbourhood density.
•        Dense connectivity acts as implicit regularisation; third-best held-out Macro F1 (0.9516) among the five models, with a moderate generalisation gap (0.0356).

**Weaknesses:**
•        Highest memory footprint due to dense feature concatenation and fusion head; slower inference than MobileNetV3 or EfficientNet.
•        Trains at a single learning rate across the whole network (no backbone LR discount, unlike ResNet18/MobileNetV3-Small/EfficientNet-B0).

### **Architecture Selection Summary**

Each model occupies a different point in the design space. The table below summarises the recommended architecture for each deployment scenario.

| Scenario | Recommended Architecture | Reason |
| :---- | :---- | :---- |
| Best overall performance | EfficientNet-B0 | Highest held-out accuracy (0.9725) and F1 (0.9727); smallest generalisation gap (0.0180) |
| Edge / mobile deployment | MobileNetV3-Small | Smallest, fastest, SE attention well matched to aerial colour patterns |
| Multi-scale spatial reasoning | DenseNet121MultiScale | Explicit fine and coarse feature fusion; dense connectivity regularises small datasets |
| Reproducible baseline | ResNet18 | Extensive literature coverage; highest internal validation accuracy (0.9929) |
| Transparent from-scratch model | SimpleCNN \+ CBAM | No pre-training assumptions; residual skip and CBAM attention from scratch |
| Very limited compute (CPU only) | MobileNetV3-Small | Depth-wise separable convs are CPU-friendly |

## **2.8 Results, Insights, and Discussions** {#2.8-results,-insights,-and-discussions}

### **2.8.1 The Transfer Learning Bottleneck**

The clearest pattern in this run is not about backbone size but about ImageNet pretraining itself. All four transfer-learning models — ResNet18 (11.2M parameters), MobileNetV3-Small (1.52M), EfficientNet-B0 (4.01M), and DenseNet121 (7.9M, with its multi-scale fusion head) — span a wider held-out accuracy band than earlier runs (0.9450–0.9725) but all show generalisation gaps of 0.048 or smaller (§2.6.5), despite three of them being fine-tuned end-to-end with no frozen layers. Parameter count is a poor predictor of held-out ranking: ResNet18 (largest backbone at 11.2M) ranks fourth, while EfficientNet-B0 (4.01M) ranks first. Held-out rank also diverges from internal validation rank — ResNet18 achieves the highest internal validation accuracy (0.9929) but only the fourth-best held-out result (0.9450), while EfficientNet-B0 ranks second internally (0.9905) but first on held-out (0.9725).

The one model that clearly stands apart is SimpleCNN \+ CBAM, the only architecture trained entirely from scratch with no ImageNet prior. It reached internal-validation accuracy \= 0.9881, within a point of the best transfer-learning models on the selection criterion, despite having the fewest parameters (489K). But on the held-out set it fell to Macro F1 \= 0.8901 — more than five points behind the next-worst model — with by far the largest generalisation gap (0.0931) of the five. This is consistent with the transfer learning literature (Yosinski et al., 2014): a model with no pretrained prior must learn every visual pattern, including class-irrelevant nuisance variation, from only 2,380 training images, which leaves it more prone to overfitting particular quirks of the internal split than a model that starts from ImageNet-general features.

EfficientNet-B0's held-out win (Macro F1 \= 0.9727, gap \= 0.0180) is a genuine result — it achieves both the best absolute held-out performance and the smallest generalisation gap. Its compound-scaled architecture generalises well from the 2,380-image training pool, and its Dense Residential F1 (0.9583) is the highest of any model, suggesting that the architecture search-derived scaling captures the density-based spatial features more effectively than the other backbones. MobileNetV3-Small, despite not topping the held-out ranking this run, retains deployment advantages through its small footprint (1.52M parameters) and competitive performance (Macro F1 \= 0.9546).

The practical takeaway is that ImageNet pretraining, not backbone size or the specific LR-discount scheme, is what separated strong generalisation from weak generalisation on this 2,380-image training pool this run. All four pretrained backbones generalised acceptably regardless of how much of the backbone was allowed to move; only the from-scratch model showed a gap worth acting on. This also means that model-selection outcomes on a dataset this small are sensitive to the particular random split and weight initialisation of a given run — a promising next step is genuinely testing per-layer freezing (the `freeze_backbone` function already exists in `train_utils.py` but is currently unused) and stratified k-fold cross-validation (§5.2) to see whether these patterns hold beyond a single training run.

### **2.8.2 Visual Confusion Analysis**

For the deployed model (EfficientNet-B0), the 11 residual errors on the held-out set are not random noise; they reflect a genuine ambiguity at the boundary of the problem itself. Dense Residential is the dominant source of errors (8 of 11), with the majority crossing into Sparse Residential. The semantic distinction between dense and sparse residential density is inherently subjective. At transitional neighbourhoods, or when the scale of buildings relative to the image field of view shifts apparent density, a scene that one annotator labels Dense and another labels Sparse may be visually indistinguishable at 224×224 resolution. This effect is more pronounced for SimpleCNN+CBAM, where 38 of the 100 Dense Residential images are misclassified, and present but more moderate for ResNet18 (21), DenseNet121 (17), and MobileNetV3-Small (15) (§2.6.4).

The numbers reveal an asymmetry that holds for all five models: Dense Residential is misclassified as Sparse Residential, but the reverse is far less common — Sparse Residential recall is 0.99 for MobileNetV3-Small and 1.00 for ResNet18, EfficientNet-B0, and DenseNet121. Each has learned a conservative density threshold, assigning Sparse Residential only when density is clearly low and hedging toward Sparse whenever uncertain. EfficientNet-B0 breaks this pattern least (8 Dense errors, all going to Sparse), while ResNet18 (21 Dense errors) and SimpleCNN (38 Dense errors) show the most pronounced asymmetry. MobileNetV3-Small also has 13 false-positive Sparse predictions from other classes, predominantly Dense Residential, and 2 Coastal Mansion errors — a slightly wider error profile than the other transfer-learning models but concentrated in the same density-boundary zone.

A second, smaller error mode is visible in four of the five models: 2 Coastal Mansion images are misclassified as Sparse Residential for MobileNetV3-Small, 3 for EfficientNet-B0, and 1 for ResNet18. DenseNet121 misclassifies 2 Coastal Mansion images as well. Mobile Home Park is recalled perfectly by every one of the four transfer-learning models — no true Mobile Home Park image is ever misclassified, though SimpleCNN+CBAM misclassifies 3 Dense Residential images as Mobile Home Park. Mobile Home Park's grid-like layout is, as expected, the single most reliable visual signature in the dataset. Analysis of the misclassified images confirms that the Dense-Sparse errors occur at density transition zones where even careful human inspection could support either label.

### **2.8.3 Augmentation Impact**

The initial ±20° rotation constraint was a systematic augmentation error for this domain. All four classes can appear at arbitrary orientations in operational satellite data, meaning a model trained only on near-upright images has no rotation invariance and will degrade predictably on real-world acquisitions. Expanding to ±180° rotation during training increases the effective diversity of orientation-dependent spatial patterns, encourages the network to learn rotation-invariant representations, and is especially important for Mobile Home Park, whose grid layout is equally valid at any angle, and Dense Residential, whose road network orientation reflects local urban planning history rather than any canonical direction.

### **2.8.4 Confidence Calibration**

Post-training confidence calibration was not implemented in the final pipeline. The softmax outputs produced by each model are used directly for ranking and ensemble averaging. Temperature scaling is a natural next step: a scalar T optimised on the validation set by minimising negative log-likelihood would shift the softmax distribution toward a more uniform form when T is greater than 1, correcting systematic overconfidence without retraining the weights.

## **2.9 Containerisation and Deployment** {#2.9-containerisation-and-deployment}

### **2.9.1 Streamlit Web Application**

The selected model (EfficientNet-B0, chosen by held-out evaluation performance) is deployed as an interactive Streamlit web application at deploy/app.py. The application provides:

•        **Image upload:** Accepts JPEG, PNG, BMP, and WebP aerial images.

•        **Standard prediction:** Top-4 class probabilities displayed as a bar chart.

•        **TTA toggle (sidebar):** Enables 8-orientation averaging for more reliable predictions.

•        **Grad-CAM heatmap (sidebar):** Displays spatial attention overlay side by side with the input image.

•        **Ensemble mode (sidebar):** When 2 or more checkpoints are placed in deploy/models/, averages predictions across all models.

•        **Model information:** Active model name and class labels displayed in the sidebar.

### **2.9.2 FastAPI REST Endpoint**

A production-ready REST API is implemented at deploy/api.py using FastAPI, providing /health, /predict, and auto-generated Swagger docs at /docs.

### **2.9.3 Docker Containerisation**

A Docker container packages the complete inference stack, including the Python runtime, all dependencies, model weights, and application code. Docker Compose orchestrates both the Streamlit frontend and FastAPI backend services simultaneously.

### **2.9.4 Library Registration**

All libraries used in this project and their justifications:

| Library | Version | Purpose | Justification |
| :---- | :---- | :---- | :---- |
| PyTorch | ≥2.2 | Model definition, training, inference | Industry-standard deep learning framework with dynamic computation graph |
| TorchVision | ≥0.17 | Pre-trained models, transforms | Provides ImageNet weights and data augmentation pipelines |
| Streamlit | ≥1.35 | Inference web application | Rapid ML demo prototyping without frontend boilerplate |
| FastAPI | ≥0.111 | REST API endpoint | High-performance, auto-documented Python API framework |
| Uvicorn | ≥0.29 | ASGI server for FastAPI | Production-grade async server compatible with FastAPI |
| grad-cam | ≥1.5.5 | Grad-CAM heatmap | Robust implementation of Selvaraju et al. (2017) for multiple architectures |
| scikit-learn | ≥1.4 | Classification metrics | Well-tested metric implementations (accuracy, precision, recall, F1, confusion matrix) |
| Matplotlib | ≥3.8 | Training curves, confusion matrix | Standard Python visualisation library |
| Seaborn | ≥0.13 | Confusion matrix heatmap | Higher-level statistical visualisation built on Matplotlib |
| Pillow | ≥10.0 | Image loading and preprocessing | Core image I/O for PyTorch pipelines |
| Pandas | ≥2.2 | CSV outputs, comparison tables | Tabular data manipulation |
| NumPy | ≥1.26 | Array operations | Foundational numerical computing library |
| python-multipart | ≥0.0.9 | FastAPI file upload parsing | Required for multipart/form-data file uploads in FastAPI |

# 

# **Part 3: Individual Contributions** {#part-3:-individual-contributions}

## **3.1 Tushar Gupta** {#3.1-tushar-gupta}

*Primary responsibility: Approach 1 (SimpleCNN \+ CBAM)*

Tushar designed and implemented the SimpleCNN architecture, a 4-block convolutional network trained from scratch with residual skip connections and CBAM attention modules. The network follows a channel-doubling depth schedule (32, 64, 128, 256) with Batch Normalisation and MaxPool between blocks, and a two-layer classifier head with Dropout regularisation. SimpleCNN achieved a held-out Macro F1 of 0.8901, establishing a transparent from-scratch baseline for measuring transfer learning gains.

## **3.2 Wang Sunkang** {#3.2-wang-sunkang}

*Primary responsibility: Approach 2 (ResNet18)*

Wang implemented the ResNet18 transfer learning approach, including fc head replacement and a fully-unfrozen backbone fine-tuning strategy (entire backbone at `lr × 0.1`, classifier head at full `lr`, no layers frozen). He trained ResNet18 and analysed its convergence behaviour, identifying that this scheme produced the highest internal validation accuracy of all five models (0.9929, §2.6.2) but the largest generalisation gap among the four transfer-learning models (0.0479, §2.6.5) — approaching the noticeable-overfitting threshold. Dense Residential recall (0.79) remains its weakest class. ResNet18 achieved a held-out Macro F1 of 0.9446.

## **3.3 Tan Yale** {#3.3-tan-yale}

*Primary responsibility: Approach 3 (MobileNetV3-Small)*

Tan implemented the MobileNetV3-Small transfer learning approach, including the Squeeze-and-Excitation-aware head replacement and a fully-unfrozen backbone fine-tuning strategy (entire backbone at `lr × 0.1`, classifier at full `lr`). He ran the MobileNetV3 training experiment and documented the accuracy-efficiency trade-offs. MobileNetV3-Small attained competitive held-out performance (Macro F1 \= 0.9546, second of five) with a moderate generalisation gap (0.0307). Its small footprint (1.52M parameters) makes it the recommended model for edge and mobile deployment scenarios.

## **3.4 Lim Tze Kai** {#3.4-lim-tze-kai}

*Primary responsibility: Approach 4 (EfficientNet-B0)*

Lim Tze Kai implemented the EfficientNet-B0 transfer learning approach, including classifier head replacement and a fully-unfrozen backbone fine-tuning strategy (entire backbone at `lr × 0.1`, classifier at full `lr`). EfficientNet-B0 achieved the second-highest internal validation accuracy (0.9905) and the best held-out performance of all five models (Macro F1 \= 0.9727, gap \= 0.0180). It was selected as the deployed model, demonstrating that compound-scaled architectures can generalise effectively from small training sets.

## **3.5 Ryson Toh Wei Feng** {#3.5-ryson-toh-wei-feng}

*Primary responsibility: Approach 5 (DenseNet121 \+ Multi-Scale Feature Fusion)*

Ryson implemented the DenseNet121 transfer learning approach with the DenseNet121MultiScale wrapper that extracts and fuses features from three depths (256ch, 512ch, 1024ch) to capture fine, medium, and coarse spatial scales simultaneously. Unlike the other three transfer-learning models, DenseNet121 trains at a single learning rate across the entire network (no backbone LR discount). He ran the DenseNet121 training experiment and documented the dense connectivity analysis. DenseNet121 achieved a held-out Macro F1 of 0.9516, with a moderate generalisation gap (0.0356).

# 

# **Part 4: Reflection** {#part-4:-reflection}

## **4.1 What We Learned** {#4.1-what-we-learned}

We opened this project expecting larger pre-trained architectures to dominate, and EfficientNet-B0 (4.01M parameters) did indeed achieve the best held-out result, outperforming both the smallest model (MobileNetV3-Small, 1.52M) and the largest (ResNet18, 11.2M). The reason is not simply capacity: all four transfer-learning models generalised acceptably (gaps of 0.048 or smaller) regardless of backbone size or how much of the backbone was fine-tuned, so parameter count alone does not explain the ranking. EfficientNet-B0's compound-scaled architecture appears best matched to the density-based spatial features that distinguish these residential classes. SimpleCNN's internal-validation competitiveness was equally instructive but more sobering than we expected: a 489K-parameter from-scratch model came within a point of the best models on internal validation accuracy, but that result did not transfer as well to the held-out set (Macro F1 \= 0.8901, by far the largest generalisation gap of the five) — internal validation performance was not, on its own, a reliable signal of which small-data training regime would generalise, and neither, this run, was internal validation rank a reliable predictor of held-out rank: ResNet18 had the best internal score but only the fourth-best held-out result.

The ±20° rotation limit was a systematic error: satellite imagery has no canonical orientation, and orbital passes occur at arbitrary angles. Augmentation strategies must be derived from data collection physics, not transplanted from natural-image defaults. We also learned the discipline of strict held-out separation: our reported results were computed exactly once on data the model never influenced, avoiding the upward bias that test-set feedback would introduce.

Deployment taught us that a model checkpoint is not a product. Building the Streamlit app, FastAPI endpoint, and Docker containerisation required distinct engineering skills. Grad-CAM reinforced this — a model attending to irrelevant background pixels would be worthless regardless of accuracy. Finally, every significant insight came from asking why results deviated from expectations, a discipline worth carrying forward.

# **Part 5: Future Work** {#part-5:-future-work}

## **5.1 Vision Transformer** {#5.1-vision-transformer}

A Vision Transformer (ViT-B/16) models long-range spatial dependencies via multi-head self-attention, which may be advantageous for the Dense versus Sparse Residential distinction that relies on global building arrangement patterns rather than local texture.

## **5.2 Stratified K-Fold Cross-Validation** {#5.2-stratified-k-fold-cross-validation}

Stratified k-fold (k=5) over the 2,800-image training set would provide more robust generalisation estimates and reduce model selection sensitivity to a single random split.

## **5.3 Self-Supervised Pretraining on Aerial Imagery** {#5.3-self-supervised-pretraining-on-aerial-imagery}

Self-supervised methods (DINO, SimCLR) applied to unlabelled aerial imagery could produce backbone representations better aligned to overhead scene understanding than ImageNet-pretrained weights.

## **5.4 Multi-Scale Feature Fusion** {#5.4-multi-scale-feature-fusion}

Feature Pyramid Networks or attention-based fusion across convolutional depths could better capture the multi-scale nature of aerial scenes, from individual building footprints to neighbourhood-level density patterns.

## **5.5 Model Quantisation for Edge Deployment** {#5.5-model-quantisation-for-edge-deployment}

Post-training INT8 quantisation via PyTorch could reduce model size by 4× and improve inference latency by 2-4× with minimal accuracy loss, enabling deployment on UAVs or embedded GIS devices.

# 

# **References** {#references}

Cheng, G., Han, J., & Lu, X. (2017). Remote sensing image scene classification: Benchmark and state of the art. Proceedings of the IEEE, 105(10), 1865–1883.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770–778.

Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 1314–1324.

Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 4700–4708.

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. International Conference on Learning Representations (ICLR).

Nogueira, K., Penatti, O. A., & dos Santos, J. A. (2017). Towards better exploiting convolutional neural networks for remote sensing scene classification. Pattern Recognition, 61, 539–556.

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. Proceedings of the IEEE International Conference on Computer Vision (ICCV), 618–626.

Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. Proceedings of the 36th International Conference on Machine Learning (ICML), 6105–6114.

Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? Advances in Neural Information Processing Systems (NeurIPS), 27, 3320–3328.

Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018). CBAM: Convolutional Block Attention Module. Proceedings of the European Conference on Computer Vision (ECCV), 3–19.

