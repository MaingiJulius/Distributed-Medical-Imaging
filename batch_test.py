# -*- coding: utf-8 -*- # Enforces UTF-8 source encoding for cross-platform compatibility
import os # Operating system library for path joining and environment variables
import sys # System library used to configure the output stream
# Force UTF-8 output on Windows terminal to prevent encoding errors with special characters
sys.stdout.reconfigure(encoding='utf-8')

# --- ENVIRONMENT CONFIGURATION ---
# These flags ensure Keras and TensorFlow use the same settings as the live production app.
os.environ['KERAS_BACKEND'] = 'tensorflow' # Explicitly sets TensorFlow as the computation backend
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' # Disables floating-point optimizations that can cause inconsistent results
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # Forces CPU inference to ensure stability on all hardware
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Level 3: Suppresses all logs except for critical Fatal errors

import numpy as np # NumPy: For array operations like color-channel swapping and softmax analysis
import tensorflow as tf # TensorFlow: The core framework for model prediction
import keras # Keras: High-level API used to enable specific security settings
from PIL import Image # PIL (Pillow): Used for image loading and pixel-accurate resizing

# SECURITY: Enable deserialization for models containing custom 'Lambda' layers
try:
    keras.config.enable_unsafe_deserialization()
except Exception:
    pass

# --- 1. SETTINGS & PATHS ---
CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity'] # Class mapping matching the training order
IMG_SIZE = 224 # Input dimension expected by MobileNetV2 architecture

# Defined local root path to ensure the script finds the .h5 model and .png samples
BASE_DIR = r"C:\Users\Admin\Desktop\CUEA\JAN-APRIL 2026\CMT 444\Project\Distributed-Medical-Imaging"

# List of ground-truth samples found in the root directory for automated verification
TEST_IMAGES = [
    ("COVID-100.png",         "COVID-19"),
    ("COVID-1003.png",        "COVID-19"),
    ("COVID-35.png",          "COVID-19"),
    ("COVID-3600.png",        "COVID-19"),
    ("COVID-3616.png",        "COVID-19"),
    ("COVID-4.png",           "COVID-19"),
    ("Lung_Opacity-1.png",    "Lung_Opacity"),
    ("Lung_Opacity-5971.png", "Lung_Opacity"),
    ("Lung_Opacity-6007.png", "Lung_Opacity"),
    ("Normal-10.png",         "Normal"),
    ("Normal-10116.png",      "Normal"),
    ("Normal-10170.png",      "Normal"),
    ("Normal-10186.png",      "Normal"),
    ("Normal-120.png",        "Normal"),
    ("Normal-15.png",         "Normal"),
    ("Normal-2.png",          "Normal"),
    ("Normal-23.png",         "Normal"),
    ("Normal-3498.png",       "Normal"),
    ("Normal-4.png",          "Normal"),
    ("Tuberculosis-1.png",    "Tuberculosis"),
    ("Tuberculosis-6.png",    "Tuberculosis"),
]

# Print header for a professional diagnostic dashboard presentation
print("=" * 72)
print("   DISTRIBUTED MEDICAL IMAGING - BATCH TEST RESULTS")
print("=" * 72)
print("Loading model...")

# Path to the final distributed weight file
model_path = os.path.join(BASE_DIR, 'models', 'distributed_medical_model.h5')

# --- 2. ARCHITECTURE RECONSTRUCTION ---
# We manually define the layers to avoid Keras 'load_model' generic errors
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_layer")

# PREPROCESSING: Scales pixels to [-1, 1] range to match MobileNetV2's training distribution
x = tf.keras.layers.Lambda(
    lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32))
)(inputs)

# AUGMENTATION PLACEHOLDERS: These enable the model to load weights that expect these layer names
x = tf.keras.layers.RandomFlip("horizontal")(x)
x = tf.keras.layers.RandomRotation(0.1)(x)

# BASE MODEL: MobileNetV2 without pre-trained weights (we use our medical weights)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None
)
x = base_model(x)

# CLASSIFICATION HEAD: Layers that recognize the 4 disease patterns
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(128, activation='relu')(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(4, activation='softmax')(x)

# Finalize the 'Model' object and inject the .h5 weights
model = tf.keras.Model(inputs, outputs)
model.load_weights(model_path)
print("Model loaded successfully!\n")

# --- 3. EXECUTION LOOP ---
results = [] # Stores detailed predicion data for later summary
correct = 0 # Counter for performance calculation

# Print table column headers
print(f"{'Image':<32} {'Expected':<15} {'Predicted':<15} {'Conf%':>7}  Result")
print("-" * 80)

for fname, expected in TEST_IMAGES:
    img_path = os.path.join(BASE_DIR, fname)
    if not os.path.exists(img_path):
        print(f"{fname:<32} -- FILE NOT FOUND --")
        continue

    # PREPROCESSING: Open as RGB and resize to match model input
    img = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    img_arr = np.array(img)
    
    # COLOR SPACE SYNC: Swaps Red and Blue channels (RGB -> BGR)
    # Why? OpenCV reads as BGR, and the Training Notebook used OpenCV standards.
    img_bgr = img_arr[:, :, ::-1]   
    batch = np.expand_dims(img_bgr, axis=0) # Adds the 'Batch' dimension [1, 224, 224, 3]

    # INFERENCE: training=False disables the dropout and rotation for stable results
    preds = model(batch, training=False).numpy()[0]
    
    # ANALYSIS: Find the index of the highest probability
    pred_idx = int(np.argmax(preds)) # E.g. [0.01, 0.98, 0.0, 0.01] -> index 1
    predicted = CLASSES[pred_idx] # Map index 1 -> 'COVID-19'
    confidence = float(preds[pred_idx]) * 100 # Convert 0.98 to 98%
    
    is_correct = (predicted == expected)
    if is_correct:
        correct += 1

    status = " [OK]   " if is_correct else " [WRONG]"
    
    # Save the full result dictionary for the final report section
    results.append({
        "file": fname, "expected": expected,
        "predicted": predicted, "confidence": confidence,
        "correct": is_correct, "all_scores": preds
    })
    
    print(f"{fname:<32} {expected:<15} {predicted:<15} {confidence:>6.1f}% {status}")

# --- 4. SUMMARY STATISTICS ---
total = len(results)
print("-" * 80)
print(f"\nOVERALL ACCURACY: {correct}/{total} = {correct/total*100:.1f}%\n")

# Breakdown performance per diagnostic category
print("=" * 72)
print("PER-CLASS BREAKDOWN:")
print("-" * 72)
for cls in CLASSES:
    cls_r = [r for r in results if r['expected'] == cls]
    if cls_r:
        n_ok  = sum(1 for r in cls_r if r['correct'])
        n_tot = len(cls_r)
        avg_c = np.mean([r['confidence'] for r in cls_r]) # Average certainty for this class
        bar   = "#" * n_ok + "-" * (n_tot - n_ok) # Visual progress bar for accuracy
        print(f"  {cls:<18} {n_ok}/{n_tot}  [{bar}]  avg conf {avg_c:.1f}%")

# DETAILED RAW OUTPUT: Useful for debugging near-misses
print()
print("=" * 72)
print("FULL SOFTMAX VECTOR (Normal / COVID-19 / Tuberc. / LungOp.):")
print("-" * 72)
for r in results:
    s   = r['all_scores']
    tag = "[OK]   " if r['correct'] else "[WRONG]"
    # Prints the probability for all 4 classes to see why the model might be confused
    print(
        f"{r['file']:<32} "
        f"{s[0]*100:5.1f}% / {s[1]*100:5.1f}% / "
        f"{s[2]*100:5.1f}% / {s[3]*100:5.1f}%  {tag}"
    )
print("=" * 72)
