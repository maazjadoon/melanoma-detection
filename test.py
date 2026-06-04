import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
from flask_app.app import generate_gradcam, predict_mc_dropout

from PIL import Image

model = tf.keras.models.load_model('flask_app/melanoma_model.h5')

print(model.summary())

# Create dummy image
img_array = np.random.rand(224, 224, 3) * 255
img = Image.fromarray(img_array.astype('uint8')).convert('RGB')
img.save('flask_app/static/uploads/dummy.jpg')

# Process dummy image like in app.py
img = tf.keras.utils.load_img('flask_app/static/uploads/dummy.jpg', target_size=(224, 224))
img_array = tf.keras.utils.img_to_array(img)
img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
img_array = np.expand_dims(img_array, axis=0)

print("Testing mc_dropout...")
mean, var = predict_mc_dropout(model, img_array, 5)
print("MC Dropout:", mean, var)

print("Testing gradcam...")
try:
    # Set app config for testing
    from flask_app.app import app
    with app.app_context():
        heatmap = generate_gradcam('flask_app/static/uploads/dummy.jpg', img_array, model)
    print("GradCAM success!", heatmap)
except Exception as e:
    print("GradCAM error:", e)
    import traceback
    traceback.print_exc()

import glob
print("Files in uploads:")
print(glob.glob("flask_app/static/uploads/*"))
