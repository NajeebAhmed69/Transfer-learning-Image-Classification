# 🌸 Transfer-Learning Image Classifier

An image-classification project that uses a **pretrained MobileNetV2** backbone from ImageNet to classify flower photos. It compares two transfer-learning strategies on the same data: **feature extraction** (frozen backbone, train only the new head) and **fine-tuning** (unfreeze the top backbone layers and train them with a very small learning rate).

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Najeeb%20Ahmed-blue?logo=linkedin)](https://www.linkedin.com/in/najeeb-ahmed-346110262/)
[![GitHub](https://img.shields.io/badge/GitHub-NajeebAhmed69-black?logo=github)](https://github.com/NajeebAhmed69)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Transfer Learning Concepts](#transfer-learning-concepts)
4. [Dataset](#dataset)
5. [Tools and Technologies](#tools-and-technologies)
6. [Project Files](#project-files)
7. [Project Workflow](#project-workflow)
8. [Model Architecture](#model-architecture)
9. [Training Strategy](#training-strategy)
10. [Evaluation Metrics](#evaluation-metrics)
11. [Results](#results)
12. [Error Analysis](#error-analysis)
13. [How to Run](#how-to-run)
14. [Using Your Own Images](#using-your-own-images)
15. [Predicting a New Image](#predicting-a-new-image)
16. [Troubleshooting](#troubleshooting)
17. [Experiments](#experiments)
18. [Limitations](#limitations)
19. [Future Improvements](#future-improvements)
20. [Author](#author)
21. [Acknowledgements and License](#acknowledgements-and-license)

---

## Project Overview

```text
New image
      ↓
Data augmentation (training only)
      ↓
MobileNetV2 preprocessing (scale pixels to [-1, 1])
      ↓
Pretrained MobileNetV2 backbone (ImageNet weights)
      ↓
Global average pooling → Dropout → New Dense softmax head
      ↓
Predicted class
```

Training happens in two stages:

1. **Stage 1, feature extraction:** the backbone is frozen and only the new head is trained.
2. **Stage 2, fine-tuning:** the top backbone layers are unfrozen and trained with a learning rate 100 times smaller.

Both stages are evaluated on the same held-out test set.

---

## Problem Statement

Given a photo, predict which class it belongs to.

- **Task type:** Multiclass image classification
- **Input:** RGB image resized to 224 × 224
- **Output:** Probability for each class and the top predicted class
- **Main metrics:** Accuracy and macro-F1

---

## Transfer Learning Concepts

| | Feature extraction | Fine-tuning |
|---|---|---|
| Pretrained layers | Frozen | Top layers unfrozen |
| What trains | New classification head only | Head plus selected backbone layers |
| Learning rate | 1e-3 | 1e-5 |
| Speed | Fast | Slower |
| Main risk | Underfitting if images differ from ImageNet | Overfitting or damaging pretrained features |
| When to use | Always first | After the head has converged |

Key practices used in this project:

- The backbone is called with `training=False`, so its `BatchNormalization` layers stay in inference mode.
- `BatchNormalization` layers stay frozen during fine-tuning.
- The model is **recompiled** after changing which layers are trainable.
- The fine-tuning learning rate is much smaller than the first-stage rate.
- Preprocessing is part of the model, so raw images can be passed in at prediction time.

---

## Dataset

- **Name:** Flowers photo dataset (TensorFlow example images)
- **Size:** About 3,670 images
- **Classes:** 5 (daisy, dandelion, roses, sunflowers, tulips)
- **Loading:** Downloaded in the notebook and read with `image_dataset_from_directory`, with no dependency on TensorFlow Datasets
- **Source:** `https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz`

### Data split

| Split | Share | Purpose |
|---|---|---|
| Training | About 80% | Fit the model |
| Validation | About 10% | Early stopping and model selection |
| Test | About 10% | Final evaluation, used once |

| Split | Images |
|---|---:|
| Training | `<add>` |
| Validation | `<add>` |
| Test | `<add>` |

---

## Tools and Technologies

| Category | Tools |
|---|---|
| Language | Python 3 |
| Deep learning | TensorFlow, Keras (MobileNetV2) |
| Evaluation | scikit-learn |
| Data handling | NumPy, Pandas |
| Visualization | Matplotlib |
| Environment | Jupyter Notebook / Google Colab |

---

## Project Files

| File | Purpose |
|---|---|
| Notebook (`.ipynb`) | Data loading, training, evaluation, and saving |
| `stage1_feature_extraction.keras` | Model saved after Stage 1, used for comparison |
| `transfer_learning_model.keras` | Final fine-tuned model |
| `class_names.json` | Class names in model output order |
| `README.md` | Project documentation |

---

## Project Workflow

1. Download and load the images.
2. Split into training, validation, and test sets.
3. Inspect sample images and class counts.
4. Cache and prefetch the data pipelines.
5. Build the model with augmentation, preprocessing, backbone, and head.
6. **Stage 1:** train the head with the frozen backbone.
7. Save the Stage 1 model.
8. **Stage 2:** unfreeze the top backbone layers and fine-tune at a low learning rate.
9. Plot combined learning curves.
10. Compare both stages on the test set.
11. Review the per-class report and confusion matrix.
12. Inspect the most confident mistakes.
13. Save the final model and class names.

---

## Model Architecture

| Layer | Details |
|---|---|
| Input | 224 × 224 × 3 image |
| Data augmentation | Random flip, rotation (0.1), zoom (0.1), contrast (0.1) |
| Preprocessing | MobileNetV2 `preprocess_input` |
| Backbone | MobileNetV2, ImageNet weights, no top |
| Pooling | GlobalAveragePooling2D |
| Dropout | 0.3 |
| Output | Dense(5), softmax |

---

## Training Strategy

| Setting | Stage 1: Feature extraction | Stage 2: Fine-tuning |
|---|---|---|
| Backbone | Frozen | Layers from index 100 onward unfrozen |
| BatchNorm layers | Inference mode | Kept frozen |
| Optimizer | Adam | Adam |
| Learning rate | 1e-3 | 1e-5 |
| Max epochs | 15 | 15 more |
| Early stopping | Patience 3 on validation loss | Patience 4 on validation loss |
| Loss | Sparse categorical cross-entropy | Sparse categorical cross-entropy |

Other details:

- Batch size 32
- Best weights are restored by early stopping
- The test set is used only once, after all tuning

---

## Evaluation Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Share of correct predictions |
| Macro-F1 | Average F1 across classes, weighting each equally |
| Per-class precision, recall, F1 | Shows which classes are easy or hard |
| Confusion matrix | Shows which classes are confused |
| Learning curves | Training versus validation accuracy and loss across both stages |

---

## Results

> Replace the placeholders with your own measured values. Do not report numbers you did not measure.

### Test-set comparison

| Strategy | Accuracy | Macro-F1 |
|---|---:|---:|
| Feature extraction | `0.8717` | `0.8667` |
| Fine-tuned | `0.9188` | `0.9151` |

**Observation:** `<describe whether fine-tuning helped, based on your numbers>`

### Per-class results of the final model

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| daisy | `0.879` | `0.927` | `0.903` |
| dandelion | `0.970` | `0.924` | `0.946` |
| roses | `0.806` | `0.951` | `0.872` |
| sunflowers | `0.961` | `0.961` | `0.961` |
| tulips | `` | `0.845` | `0.893` |



---

## Error Analysis

Common causes of mistakes in flower classification:

| Pattern | Description |
|---|---|
| Similar-looking classes | Some flowers share colors or shapes |
| Cluttered backgrounds | Leaves, grass, or hands distract the model |
| Multiple flowers in one photo | The label may match only one of them |
| Unusual angles or lighting | Rare viewpoints are harder |
| Label noise | Some images may be mislabeled |

> Add your own observations here, including which class pairs were confused most and what you saw in the most confident mistakes.

---

## How to Run

### Requirements

```text
tensorflow
scikit-learn
pandas
numpy
matplotlib
pillow
```

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib pillow
```

### Notebook steps

| Order | Step |
|---|---|
| 1 | Install libraries |
| 2 | Imports and settings |
| 3 | Download and load the images |
| 4 | Look at the data |
| 5 | Speed up the pipeline |
| 6 | Build the model |
| 7 | Stage 1: feature extraction |
| 8 | Stage 2: fine-tuning |
| 9 | Learning curves |
| 10 | Final test comparison |
| 11 | Per-class report and confusion matrix |
| 12 | Most confident mistakes |
| 13 | Save the model and predict |

> Run the final test comparison only once, after all tuning is finished.

### Hardware note

A GPU speeds up training considerably. Google Colab's free GPU runtime is enough for this project.

---

## Using Your Own Images

Create one folder per class, named after the class:

```text
my_images/
    class_a/
    class_b/
    class_c/
```

In the notebook, set:

```python
data_dir = "my_images"
```

and skip the download lines. Aim for at least 100 images per class, with varied lighting, angles, and backgrounds. Class names are read from the folder names.

---

## Predicting a New Image

```python
import json
from tensorflow import keras
import numpy as np

model = keras.models.load_model("transfer_learning_model.keras")
class_names = json.load(open("class_names.json", encoding="utf-8"))

img = keras.utils.load_img("your_photo.jpg", target_size=(224, 224))
arr = keras.utils.img_to_array(img)[None, ...]

probs = model.predict(arr, verbose=0)
for i in probs.argsort()[::-1][:3]:
    print(f"{class_names[i]}: {probs[i]:.1%}")
```

The model includes its own preprocessing, so pass raw pixel values from 0 to 255.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Download blocked or fails | Download the archive in your browser, extract it, and point `data_dir` to the extracted folder |
| `StopIteration` when finding the data folder | Print the extracted contents and set `data_dir` manually |
| Out-of-memory error | Reduce batch size or remove `.cache()` |
| Very slow training | Use a GPU runtime |
| Stage 1 model fails to load for comparison | Rerun the Stage 1 cell so the saved file exists |
| Fine-tuning hurts accuracy | Lower the learning rate to 1e-6 or unfreeze fewer layers |

---

## Experiments

| Experiment | Change | What to observe |
|---|---|---|
| 1 | Feature extraction only vs plus fine-tuning | Whether fine-tuning helps your data |
| 2 | Unfreeze point of 50, 100, or 130 | How many layers to unfreeze |
| 3 | Fine-tuning learning rate of 1e-4, 1e-5, or 1e-6 | Sensitivity to learning rate |
| 4 | With vs without augmentation | Effect on overfitting |
| 5 | Train on 10% of the images | Where transfer learning helps most |
| 6 | MobileNetV2 vs EfficientNetB0 | Accuracy versus size and speed |
| 7 | Small CNN trained from scratch | Value of pretraining |

---

## Limitations

- The dataset is small and covers only five flower types.
- The model cannot recognize classes outside its training set and will force every image into one of the five.
- Photos from different cameras, regions, or lighting may behave differently from the training images.
- Fine-tuning on a small dataset can overfit, so gains may be small.
- Probabilities are not guaranteed to be perfectly calibrated.
- Results depend on random initialization and the split, so repeated runs may differ slightly.
- This is a learning project, not a tool for plant identification in the real world.

---

## Future Improvements

- Try EfficientNet or other pretrained backbones
- Add test-time augmentation
- Add an "unknown" class or a confidence threshold
- Add Grad-CAM visualizations to show which regions drive predictions
- Train on a larger dataset such as Oxford Flowers 102
- Run multiple seeds and report mean and spread
- Deploy a Streamlit or Gradio app for uploading photos
- Convert the model to TensorFlow Lite for mobile use

---

## Author

**Najeeb Ahmed**
Machine Learning and Data Science Learner

- 💼 LinkedIn: [Najeeb Ahmed](https://www.linkedin.com/in/najeeb-ahmed-346110262/)
- 💻 GitHub: [NajeebAhmed69](https://github.com/NajeebAhmed69)
- 📧 Email: [najeebahmd69@gmail.com](mailto:najeebahmd69@gmail.com)

If you found this project useful or have suggestions, feel free to connect or open an issue.

---

## Acknowledgements and License

- Dataset: Flowers photo dataset provided as a TensorFlow example dataset.
- Pretrained weights: MobileNetV2 trained on ImageNet, via Keras Applications.
- Frameworks: TensorFlow, Keras, scikit-learn, Matplotlib, Pandas, NumPy.

Check the dataset and pretrained-model terms for your intended use, and add your own project license here, for example MIT.