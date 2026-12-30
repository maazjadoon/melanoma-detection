import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import cv2

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow Version:", tf.__version__)

# ==========================================
# WEEK 1: Dataset Collection & Preprocessing
# ==========================================
print("\n--- WEEK 1: Preprocessing & Baseline Model ---")

# Define Data Paths (Placeholder for ISIC dataset)
# Organize your data into 'data/train' and 'data/val' with subfolders 'benign' and 'malignant'
TRAIN_DIR = 'data/train'
VAL_DIR = 'data/val'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = int(os.getenv('EPOCHS', '10'))  # per training phase
MODEL_PATH = os.path.join('flask_app', 'melanoma_model.h5')  # where the web app loads it

# Data Augmentation & Normalization
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input, # Normalizes from -1 to 1 for MobileNetV2
    rotation_range=30,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    width_shift_range=0.2,
    height_shift_range=0.2
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

try:
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary'
    )
    val_generator = val_datagen.flow_from_directory(
        VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary', shuffle=False
    )
    HAS_DATA = train_generator.samples > 0 and val_generator.samples > 0
except FileNotFoundError:
    HAS_DATA = False
if not HAS_DATA:
    print("Warning: Dataset directories not found. Please ensure ISIC dataset is placed in 'data/train' and 'data/val'.")
    print("Training will be skipped.")

# Baseline Architecture
# input_tensor keeps the backbone layers in the top-level graph, so Grad-CAM can
# reach 'Conv_1' (here and in flask_app/app.py)
inputs = Input(shape=(224, 224, 3))
base_model = MobileNetV2(input_tensor=inputs, include_top=False, weights='imagenet')
base_model.trainable = False # Freeze base layers

# To implement MC Dropout later, we specify training=True in the Dropout layer
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation='relu')(x)
# Set training=True to keep dropout active during inference for MC Dropout
x = Dropout(0.5)(x, training=True) 
outputs = Dense(1, activation='sigmoid')(x)

baseline_model = Model(inputs, outputs)

baseline_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                       loss='binary_crossentropy',
                       metrics=['accuracy', tf.keras.metrics.Recall(name='recall')])

print(baseline_model.summary())

# Train the baseline model (only when the dataset is present)
if HAS_DATA:
    history_baseline = baseline_model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS
    )

# ==========================================
# WEEK 2: Fine-Tuning & Recall Optimization
# ==========================================
print("\n--- WEEK 2: Fine-Tuning & Evaluation ---")

# Unfreeze the last 20 layers of the base model
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False
# Keep BatchNorm in inference mode so fine-tuning does not destroy its statistics
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

# Compile with a lower learning rate for fine-tuning
fine_tune_optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5)

baseline_model.compile(optimizer=fine_tune_optimizer,
                       loss='binary_crossentropy',
                       metrics=['accuracy', tf.keras.metrics.Recall(name='recall')])

# Recall Optimization: Adjusting Class Weights
# Malignant (Class 1) is usually minority. Give it a higher weight.
class_weight = {0: 1.0, 1: 3.0}

# Fine-tune and save (only when the dataset is present)
if HAS_DATA:
    history_finetune = baseline_model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        class_weight=class_weight
    )
    baseline_model.save(MODEL_PATH)

def evaluate_model(model, val_gen):
    """ Evaluate model and generate confusion matrix & ROC curve """
    val_gen.reset()
    y_true = val_gen.classes
    y_pred_prob = model.predict(val_gen)
    
    # Adjust threshold for high recall
    threshold = 0.4 
    y_pred = (y_pred_prob > threshold).astype(int).ravel()
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"Metrics (Threshold {threshold}):")
    print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1-Score: {f1:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix (Focus on minimizing False Negatives)')
    plt.savefig('confusion_matrix.png')
    plt.close()
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    plt.close()

# ==========================================
# WEEK 3: Grad-CAM & Monte Carlo Dropout
# ==========================================
print("\n--- WEEK 3: Grad-CAM & MC Dropout ---")

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    Generates a Grad-CAM heatmap.
    """
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def save_and_display_gradcam(img_path, heatmap, cam_path="cam.jpg", alpha=0.4):
    """
    Overlays Grad-CAM heatmap onto the original image.
    """
    img = cv2.imread(img_path)
    if img is None: return
    img = cv2.resize(img, (224, 224))
    
    heatmap = np.uint8(255 * heatmap)
    jet = plt.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    
    jet_heatmap = tf.keras.utils.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.utils.img_to_array(jet_heatmap)
    
    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = tf.keras.utils.array_to_img(superimposed_img)
    superimposed_img.save(cam_path)

def mc_dropout_predict(model, img_array, num_samples=30):
    """
    Monte Carlo Dropout for uncertainty estimation.
    Runs the model 'num_samples' times with dropout active.
    """
    predictions = []
    # Loop over inference multiple times. Dropout(training=True) makes predictions distinct.
    for _ in range(num_samples):
        predictions.append(model.predict(img_array, verbose=0))
    
    predictions = np.array(predictions)
    mean_pred = np.mean(predictions, axis=0)[0][0]
    variance = np.var(predictions, axis=0)[0][0]
    
    # Define uncertainty threshold
    is_uncertain = variance > 0.05
    
    return mean_pred, variance, is_uncertain

if HAS_DATA:
    evaluate_model(baseline_model, val_generator)
    print(f"Done. Model saved to {MODEL_PATH}")
else:
    print("No dataset found, so nothing was trained. Add data/train and data/val, then run again.")
