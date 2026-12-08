# 🧠 Brain Tumor MRI Classifier

A deep learning project that classifies brain MRI slices into four categories and explains its predictions with Grad-CAM heatmaps.

🔗 **Live demo:** [PUT-YOUR-APP-LINK-HERE](PUT-YOUR-APP-LINK-HERE)

> ⚠️ Educational project only. This is **not** a medical diagnosis tool.

## Features
- 4-class classification: glioma, meningioma, pituitary tumor, no tumor
- Confidence score for every class
- Grad-CAM heatmap showing which regions influenced the decision
- Sample images for one-click testing, or upload your own

## Results
- **Test accuracy: 94%** on 1,600 held-out images (400 per class)
- Baseline CNN: 86.5% → with augmentation: 90.3% → with BatchNorm, deeper network and OneCycleLR: 94%

| Class | Precision | Recall |
|---|---|---|
| glioma | 0.99 | 0.80 |
| meningioma | 0.92 | 0.96 |
| notumor | 0.88 | 1.00 |
| pituitary | 0.98 | 1.00 |

## Model
- Custom CNN in PyTorch: 4 convolutional blocks (Conv, BatchNorm, ReLU, MaxPool), then a fully connected classifier with Dropout
- Input: 128x128 grayscale
- Training: Adam with weight decay, OneCycleLR, 25 epochs, augmentation (flip, rotation, brightness/contrast)
- Dataset: Brain Tumor MRI Dataset (Kaggle), 5,600 training and 1,600 test images

## Limitations
- Glioma is the weakest class: some cases are predicted as "notumor" or meningioma. Missing a tumor is the most serious error type in a medical context.
- The model was trained on a single public dataset, with no external validation.
- It only works on brain MRI slices. Other images can still produce confident but meaningless predictions.
- Grad-CAM shows influential regions, not exact tumor location. In some samples the model also attends to the skull border, which suggests it partly uses dataset-specific cues.
- The best epoch was chosen using test accuracy, so the reported number is slightly optimistic.

## Tech stack
Python, PyTorch, torchvision, Streamlit, scikit-learn, Google Colab

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
