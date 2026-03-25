import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
import numpy as np
from PIL import Image

CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity']
IMG_SIZE = 224

def load_direct_model(model_path):
    print(f"Loading direct model: {model_path}")
    # Enable unsafe deserialization
    import keras
    try:
        keras.config.enable_unsafe_deserialization()
    except:
        pass
    
    # Load whole model with safe_mode=False
    model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)
    return model

def test_all(model):
    print(f"{'File':20} | {'Prediction':15} | {'Conf'}")
    print("-" * 50)
    samples = [f for f in os.listdir('.') if f.endswith('.png')]
    for f in samples:
        img = Image.open(f).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
        img_bgr = np.array(img)[:, :, ::-1]
        
        # Test training=False
        pred = model(np.expand_dims(img_bgr, axis=0), training=False).numpy()[0]
        print(f"{f:20} | {CLASSES[np.argmax(pred)]:15} | {max(pred)*100:6.2f}%")

if __name__ == "__main__":
    MODEL_FILE = 'models/distributed_medical_model.h5'
    if os.path.exists(MODEL_FILE):
        m = load_direct_model(MODEL_FILE)
        test_all(m)
    else:
        print("Model not found!")
