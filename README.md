# Kidney Stone Detection in CT Scans using Deep Learning

Binary classification of coronal CT images into **Kidney_stone** and **Normal** using an **XResNet50** convolutional neural network built with [fastai](https://docs.fast.ai/) and PyTorch.

This repository holds the code, dataset and paper for *"Performance Analysis of Kidney Stone Detection in CT Scans using Deep Learning"* (Chandigarh University, Department of Computer Science & Engineering).

| Metric (held-out test set, 346 images) | Kidney_stone | Normal | Overall |
|---|---|---|---|
| Precision | 0.98 | 0.96 | 0.97 |
| Recall | 0.96 | 0.98 | 0.97 |
| F1-score | 0.97 | 0.97 | 0.97 |
| **Accuracy** | | | **97%** |

---

## Repository structure

```
.
├── Kidney_stone_detection_Xresnet50.ipynb      # Training + evaluation notebook
├── Dataset/
│   ├── Train/
│   │   ├── Kidney_stone/   # 625 images
│   │   └── Normal/         # 828 images
│   └── Test/
│       ├── Kidney_stone/   # 165 images
│       └── Normal/         # 181 images
├── Kidney Stone Detection - Deep Learning .pdf            # Final paper (PDF)
├── Kidney Stone Detection - Deep Learning Project.docx   # Paper draft
├── IEEE Conference Template - Kidney Stone Detection.docx # IEEE-format draft
├── IEEE Conference Template A4.pages                      # IEEE-format draft (Pages)
└── Research paper content.txt                             # Plain-text paper content
```

## Dataset

- **1,799** coronal CT slices in PNG format (DICOM-UID filenames, anonymised).
- Two classes, sorted into folders. The folder name is the label.

| Split | Kidney_stone | Normal | Total |
|---|---|---|---|
| Train | 625 | 828 | 1,453 |
| Test | 165 | 181 | 346 |
| **Total** | **790** | **1,009** | **1,799** |

During training, the `Train` folder is further split **80 / 20** at random (`seed=23`): **1,163** images for training and **290** for validation. The `Test` folder is used only for the final evaluation.

## Method

### Pre-processing and augmentation
| Stage | Transform |
|---|---|
| Item (CPU, per image) | `Resize(512, method="squish")` |
| Batch (GPU) | `RandomResizedCropGPU(size=224, min_scale=0.75)`, `Rotate()`, `Zoom()` |

### Model
- **Body:** `xresnet50` from `fastai.vision.models.xresnet` (an improved ResNet-50 that follows the "Bag of Tricks" changes to the stem and downsampling path).
- **Head:** `create_head(2048, 2)`: concat pooling, BatchNorm, dropout and linear layers ending in 2 outputs.
- **Loss:** `CrossEntropyLossFlat`
- **Metric:** accuracy

### Training
```python
learn = Learner(dls, model, loss_func=CrossEntropyLossFlat(), metrics=accuracy)
learn.fit_one_cycle(10, 1e-2)     # one-cycle LR schedule, max LR 1e-2
learn.save('kidney-50')
```

### Evaluation
The saved weights are loaded into a new learner whose validation set is the `Test` folder (`GrandparentSplitter(train_name='Train', valid_name='Test')`). A confusion matrix and classification report are then produced with `ClassificationInterpretation`.

## Results

Classification report on the **unseen test set** (346 images):

```
              precision    recall  f1-score   support

Kidney_stone       0.98      0.96      0.97       165
      Normal       0.96      0.98      0.97       181

    accuracy                           0.97       346
   macro avg       0.97      0.97      0.97       346
weighted avg       0.97      0.97      0.97       346
```

These figures work out to about 6 missed stones out of 165 and about 4 false alarms out of 181. The paper reports a peak accuracy of **96.82%**.

## Getting started

### Requirements
- Python 3.9+
- PyTorch (developed with 2.2.1)
- fastai / fastbook
- A CUDA GPU is strongly recommended. The notebook was run on Google Colab.

```bash
python3 -m venv KS_env && source KS_env/bin/activate
pip install -U fastbook jupyter
```

### Run
```bash
jupyter notebook Kidney_stone_detection_Xresnet50.ipynb
```
Then run the cells from top to bottom. The notebook expects `Dataset/` in the working directory (`path = Path('Dataset')`).

> **Note:** The cell that loads the trained weights for test evaluation uses a hard-coded Colab path (`/content/gdrive/My Drive/Deep/Stone/kidney-50`). When running locally, change it to `Dataset/kidney-50`, which is where `learn.save(path/'kidney-50')` writes the weights. The trained `.pth` weights are not included in this repository.

## Notes on reproducibility

The notebook and the paper differ in a few places. Keep this in mind when reproducing the results:

| Item | Notebook | Paper |
|---|---|---|
| Epochs | 10 (`fit_one_cycle(10, 1e-2)`) | 40 |
| Batch size | fastai default (64) | 16 |
| Pre-training | `xresnet50(pretrained=False)`, trained from scratch | Described as "pre-trained XResNet50" |
| Validation split | 20% of `Train` (290 images) | Described as 20% of all 1,799 images (346) |

- **Duplicate images and train/test leakage:** checking file hashes (MD5) finds **1,784 unique images** out of 1,799 files:
  - **9** `Test/Kidney_stone` images are byte-identical to images in `Train/Kidney_stone`. That is about 5% of the stone test class, so the test score is slightly optimistic.
  - **6** `Train/Normal` images are exact duplicates within the training set. These are mostly the `* - Kopya.png` files ("Kopya" is Turkish for "copy").
  - Removing these duplicates would give a cleaner benchmark.
- The training log and loss-curve outputs in the committed notebook are incomplete because the progress output was not saved. Only the final test-set report is kept.
- `RandomSplitter` uses `seed=23`, but GPU augmentation and weight initialisation are not seeded, so exact numbers will vary from run to run.

## Limitations and future work
- Small, single-source dataset. The model has not been validated on CT scans from other hospitals, scanners or protocols.
- The model only classifies whole slices. It does not localise or segment stones.
- Possible next steps: use ImageNet-pretrained weights, add explainability (Grad-CAM), use ensembles or attention-based architectures, add 3D and multi-slice context, and validate on external data.

> ⚠️ **Disclaimer:** This is a research and academic project. It is **not** a medical device and must not be used for clinical diagnosis.

## Authors
Chandigarh University, Mohali, India (Computer Science & Engineering)

- Parth Sharma
- Md. Musadiq Khan
- Pallab Sonowal
- Sanjana Singh
- Harshit Verma

Guided by Er. Pooja.

## Acknowledgements
- [fastai](https://github.com/fastai/fastai) and [fastbook](https://github.com/fastai/fastbook)
- The coronal CT kidney-stone dataset and the problem framing build on prior work on automated kidney stone detection from coronal CT images (Yildirim et al., *Computers in Biology and Medicine*, 2021).
