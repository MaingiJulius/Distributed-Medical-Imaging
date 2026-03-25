import os # Operating system library for environment variable control
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Level 3: Suppresses non-critical warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # Forces CPU usage for predictable results

import tensorflow as tf # Core logic for reconstruction and weight loading
import numpy as np # Array operations for probability analysis
from PIL import Image # Image library for opening and resizing samples

# --- 1. CONFIGURATION ---
CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity'] # Class indices 0, 1, 2, 3
IMG_SIZE = 224 # Standard resolution for the medical CNN

# This helper function builds a fresh copy of the "Clinical Architecture"
def load_model(model_path):
    # Manually define high-level I/O nodes
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # Preprocessing: Normalizes raw 0-255 pixels to MobileNetV2's [-1, 1] range
    x = tf.keras.layers.Lambda(lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)))(inputs)
    
    # Augmentation: Enabled so weight file names match the expected layer list
    x = tf.keras.layers.RandomFlip("horizontal")(x)
    x = tf.keras.layers.RandomRotation(0.1)(x)
    
    # Core: MobileNetV2 (Feature extractor)
    base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    x = base_model(x)
    
    # Classification Head: Dense layers for pathology recognition
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(4, activation='softmax')(x)
    
    # Bundle into a Model object and inject the .h5 weights
    model = tf.keras.Model(inputs, outputs)
    model.load_weights(model_path)
    return model

# This function runs a single image through the model twice to check for mode-drift
def test(model, img_path):
    if not os.path.exists(img_path): return
    
    # Preprocessing: Load -> Resize -> Convert to NumPy
    img = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    img_bgr = np.array(img)[:, :, ::-1] # Swap RGB to BGR for training alignment
    
    # TEST: Compare global prediction (False) vs batch-specific prediction (True)
    # Why? If results differ, it means the BatchNormalization layers are unstable.
    pred_f = model(np.expand_dims(img_bgr, axis=0), training=False).numpy()[0]
    pred_t = model(np.expand_dims(img_bgr, axis=0), training=True).numpy()[0]
    
    print(f"File: {img_path}")
    # F: Displays result with Dropout/Augmentation OFF (Standard Inference)
    print(f"  F: {CLASSES[np.argmax(pred_f)]} ({max(pred_f)*100:.1f}%) | {pred_f.round(3)}")
    # T: Displays result with Dropout/Augmentation ON (Simulated Training)
    print(f"  T: {CLASSES[np.argmax(pred_t)]} ({max(pred_t)*100:.1f}%) | {pred_t.round(3)}")

# EXECUTION: Point to established ground-truth samples from the root directory
if __name__ == "__main__":
    m = load_model('models/distributed_medical_model.h5')
    
    known_samples = [
        'Normal-10.png',
        'COVID-100.png',
        'Tuberculosis-1.png',
        'Lung_Opacity-1.png'
    ]
    
    for s in known_samples:
        test(m, s)
