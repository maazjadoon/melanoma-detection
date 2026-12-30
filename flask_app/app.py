import os
import numpy as np
import cv2
import tensorflow as tf
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
import matplotlib.pyplot as plt
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Disable GPU
# -------------------------------
# Flask setup
# -------------------------------
app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['CAM_FOLDER'] = os.path.join(BASE_DIR, 'static', 'cams')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['CAM_FOLDER'], exist_ok=True)

# -------------------------------
# Load model automatically
# -------------------------------
if os.path.exists(os.path.join(BASE_DIR, 'melanoma_model.h5')):
    MODEL_PATH = os.path.join(BASE_DIR, 'melanoma_model.h5')
elif os.path.exists(os.path.join(BASE_DIR, 'model.h5')):
    MODEL_PATH = os.path.join(BASE_DIR, 'model.h5')
else:
    MODEL_PATH = None

if MODEL_PATH:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded from:", MODEL_PATH)
else:
    model = None
    print("Warning: No model file found. Upload a trained model first.")

IMG_SIZE = (224, 224)
THRESHOLD = 0.4  # Optimized for recall
UNCERTAINTY_VAR = 0.05  # MC Dropout variance threshold

# -------------------------------
# Grad-CAM functions
# -------------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name='Conv_1'):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        # For binary classification, predictions shape is (batch_size, 1)
        predictions = tf.convert_to_tensor(predictions)
        class_channel = predictions[0]  # single image
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap,0)/(tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def generate_gradcam(img_path, img_array, model, alpha=0.4):
    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name='Conv_1')
    
    import cv2
    from PIL import Image
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224,224))
    
    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = np.uint8(255 * heatmap)
    jet = cv2.cvtColor(cv2.applyColorMap(heatmap, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    
    superimposed = cv2.addWeighted(img, 1-alpha, jet, alpha, 0)
    superimposed = Image.fromarray(superimposed)
    
    filename = 'gradcam_' + os.path.basename(img_path)
    save_path = os.path.join(app.config['CAM_FOLDER'], filename)
    superimposed.save(save_path)
    return filename
# -------------------------------
# MC Dropout prediction
# -------------------------------
def predict_mc_dropout(model, img_array, n_iter=30):
    preds = [model(img_array, training=True).numpy()[0][0] for _ in range(n_iter)]
    mean_pred = np.mean(preds)
    variance = np.var(preds)
    return mean_pred, variance

# -------------------------------
# Flask routes
# -------------------------------
@app.route('/', methods=['GET','POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return "No file uploaded"
        file = request.files['file']
        if file.filename == '':
            return "No file selected"
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        if model is None:
            return "Model not found. Please train the model and save it as melanoma_model.h5"

        # Preprocess
        img = tf.keras.utils.load_img(filepath, target_size=IMG_SIZE)
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)

        # Prediction & uncertainty
        mean_prob, variance = predict_mc_dropout(model, img_array)
        prediction = "Malignant Melanoma" if mean_prob > THRESHOLD else "Benign"
        confidence = "High Confidence" if variance < UNCERTAINTY_VAR else "Low Confidence (Dermatologist Review Required)"

        # Grad-CAM
        gradcam_filename = generate_gradcam(filepath, img_array, model)

        return render_template('result.html',
                               orig_img=filename,
                               gradcam_img=gradcam_filename,
                               prediction=prediction,
                               probability=f"{mean_prob*100:.2f}%",
                               uncertainty=f"Var: {variance:.4f} ({confidence})")
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)