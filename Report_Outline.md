# Melanoma Detection AI: Explainable and Uncertainty-Aware Deep Learning System

## 1. Introduction
* **Problem Statement:** Melanoma is the deadliest form of skin cancer. Early detection is critical, but clinical diagnosis can be subjective. While standard Deep Learning models provide high accuracy, they often lack explainability and give purely deterministic predictions, making them unsafe as standalone medical tools.
* **Objectives:** 
  1. Build a robust Convolutional Neural Network (CNN) based on MobileNetV2 to classify dermoscopic images (benign vs. malignant).
  2. Prioritize high recall to drastically reduce False Negatives.
  3. Implement **Grad-CAM** to visualize where the AI is looking, enhancing doctor trust.
  4. Implement **Monte Carlo (MC) Dropout** to quantify the AI's predictive uncertainty, flagging edge cases for human review.

## 2. Dataset and Preprocessing
* **Dataset:** ISIC Skin Lesion Dataset.
* **Preprocessing:** Images resized to 224x224 and normalized (values between -1 and 1) to match MobileNetV2 requirements.
* **Data Augmentation:** rotation, zoom, horizontal/vertical flipping, and shifting applied to mimic varying dermatology capture angles and overcome small dataset sizes.
* **Class Imbalance Handling:** Malignant lesions are traditionally underrepresented. This was countered using `class_weights` scaling the minority class loss higher.

## 3. Model Architecture and Training
* **Baseline Transfer Learning:** MobileNetV2 loaded with pre-trained ImageNet weights (base frozen). A custom classification head featuring GlobalAveragePooling and Dropout(0.5) was appended. 
* **Fine-Tuning:** The top 20 layers of MobileNetV2 were subsequently un-frozen. The model was trained with a micro-learning rate (`1e-5`) using Adam to smoothly adapt edge detectors to melanoma-specific features without catastrophic forgetting.
* **Recall Optimization:** A custom decision threshold (e.g., probability > 0.4 instead of 0.5) was utilized. In medicine, maximizing Recall (reducing missed cancer diagnoses) is strictly prioritized over overall Accuracy.

## 4. Results and Analysis
* **Confusion Matrix:** Details the True Positives, True Negatives, False Positives, and False Negatives. Focus is placed heavily on keeping the FN quadrant as close to zero as possible.
* **ROC Curve & AUC:** Visual demonstration of the classifier’s diagnosis capability across different threshold cutoffs. 

## 5. Explainability and Uncertainty
* **Grad-CAM Visualizations:** Heatmaps extracted from `out_relu` (the last convolutional layer) overlaid on original images. These heatmaps confirm if the model is inspecting the actual mole structure (asymmetry, border irregularities) rather than artifacts like skin hair or ruler markers in the image.
* **Monte Carlo Dropout Discussion:** In traditional models, inference is deterministic. By keeping `training=True` in the Dropout layer during inference, the network drops random neurons across 30 inferences per image. 
  * *Low Variance:* The model consistently predicts the same outcome — High AI Confidence.
  * *High Variance:* The model's predictions fluctuate wildly depending on which neurons are active — The model is "uncertain". These images are deferred to a human dermatologist immediately.

## 6. Implementation & Web App
* Developed a Flask Web API capable of receiving user dermoscopy uploads.
* Processes image in real-time, displaying structural warnings, Grad-CAM overlays, and Uncertainty Variance metrics via a clear Bootstrap UI.

## 7. Conclusion
This project successfully transitions a "Black Box" CNN into a clinical support tool. By pairing robust Transfer Learning with Grad-CAM and MC Dropout, the framework acts not to replace dermatologists, but to triage cases responsibly while explaining its diagnosis and its own limitations.
