import os # Standard library for directory and file path management
# Suppress TF logs: Set level to 3 to ignore everything except CRITICAL errors 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # Disable GPU to ensure stable CPU-based prediction

import tensorflow as tf # Core framework for the math and prediction engine
import numpy as np # Array library for matrix manipulation and channel swapping
from PIL import Image # Image library for raw pixel loading and resizing

# --- 1. METADATA & ARCHITECTURE ---
# These must match the training phase EXACTLY or the weights will load incorrectly
CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity']
IMG_SIZE = 224 # MobileNetV2 requires 224x224 pixels

# Reconstruction helper: Re-assembles the 'Layers' so the Weights have a skeleton to sit in.
def load_model(model_path):
    print(f"Loading weights from: {model_path}")
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # Preprocessing: Scales 0-255 pixels -> [-1, 1] range
    x = tf.keras.layers.Lambda(lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)))(inputs)
    
    # Placeholders for Augmentation layers (they don't change pixels during inference but exist in the .h5)
    x = tf.keras.layers.RandomFlip("horizontal")(x)
    x = tf.keras.layers.RandomRotation(0.1)(x)
    
    # Internal: MobileNetV2 base (weights=None because we load our own clinical weights)
    base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    x = base_model(x)
    
    # Output Head: Compresses feature maps into 4 class-probabilities
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(4, activation='softmax')(x)
    
    # Create the Model object and inject the .h5 weights binary
    model = tf.keras.Model(inputs, outputs)
    model.load_weights(model_path)
    return model

# This function mimics the PRODUCTION application logic for fair testing
def test_image(model, img_path):
    if not os.path.exists(img_path):
        print(f"File not found: {img_path}")
        return

    # Image preparation - Must match app.py logic EXACTLY
    image = Image.open(img_path)
    # resize: Downscales high-res medical X-rays to the 224x224 'Brain' size
    img_proc = image.convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    img_uint8 = np.array(img_proc)
    
    # RGB to BGR conversion: Essential if the model was trained using OpenCV
    img_bgr = img_uint8[:, :, ::-1]
    
    # expand_dims: Converts [224, 224, 3] image to [1, 224, 224, 3] 'Batch' of 1
    img_batch = np.expand_dims(img_bgr, axis=0) 
    
    # PREDICTION: Returns a vector like [0.01, 0.98, 0.00, 0.01]
    predictions = model.predict(img_batch, verbose=0)[0]
    res_idx = np.argmax(predictions) # Find the highest probability index
    
    print(f"Result for {os.path.basename(img_path)}: {CLASSES[res_idx]} ({predictions[res_idx]*100:.2f}%)")
    # full distribution: Shows the model's second-guesses for clinical transparency
    print(f"Full Distribution: {dict(zip(CLASSES, predictions))}\n")

# Main Execution Switch
if __name__ == "__main__":
    MODEL_FILE = os.path.join('models', 'distributed_medical_model.h5')
    if not os.path.exists(MODEL_FILE):
        print("Model file not found in models/ folder!")
    else:
        m = load_model(MODEL_FILE)
        
        # Array of ground-truth Normal, COVID, TB, and Opacity samples in root
        test_images = [
            'Normal-4.png',
            'Normal-2.png',
            'Normal-10.png',
            'COVID-4.png',
            'Tuberculosis-6.png',
            'Lung_Opacity-1.png'
        ]
        
        for img in test_images:
            test_image(m, img)
