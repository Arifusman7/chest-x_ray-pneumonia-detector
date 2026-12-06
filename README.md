# Chest X-Ray Pneumonia Detector (Streamlit app)

A small web app that predicts **NORMAL vs PNEUMONIA** from a chest X-ray using a MobileNetV2 transfer-learning model.

> Educational project only. Not a medical device. Do not use it to diagnose anyone.

## Results (Kaggle test set, 624 images, threshold 0.5)
| Model | ROC-AUC | Pneumonia recall | NORMAL recall | Accuracy |
|---|---|---|---|---|
| Baseline CNN | 0.885 | 0.926 | 0.547 | 0.784 |
| MobileNetV2 (used here) | 0.956 | 0.946 | 0.782 | 0.885 |

## Features
- Upload a chest X-ray and get the pneumonia probability and a NORMAL / PNEUMONIA label
- Adjustable decision threshold
- Grad-CAM heatmap showing which regions pushed the score up (where the model looked, not where disease is)

## Run it locally
1. Put `chest_xray_mobilenetv2.keras` in this folder, next to `app.py`.
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

## Limitations
- Trained on young children's X-rays from one hospital.
- Validation scores were higher than test scores, so real-world performance may be lower.
- About 1 in 5 normal X-rays were flagged as pneumonia in testing.
- The app cannot check that an uploaded image is really a chest X-ray.

Dataset: Kaggle, Chest X-Ray Images (Pneumonia). Original data: Kermany et al., 2018.
