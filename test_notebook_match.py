import os # Standard library used to interact with the file system (listing files and environment variables)

# --- SETTING STABLE ENVIRONMENT DEFAULTS ---
# These are identical to app.py to ensure the model behaves exactly the same way in the test script.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Level 3: Suppresses all logs except for Fatal Errors to keep the output clean
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # Forces CPU usage to avoid GPU initialization delays or memory conflicts

import tensorflow as tf # TensorFlow: The main deep learning framework used for building and loading the model
import numpy as np # NumPy: Used for processing image arrays and calculating probabilities
from PIL import Image # PIL (Pillow): Used to open, convert, and resize image files found in the root folder

# --- 1. CONFIGURATION ---
CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity'] # The specific 4 diagnostic classes in order
IMG_SIZE = 224 # The target resolution (224x224) required by the MobileNetV2 architecture

# --- 2. ARCHITECTURE RECONSTRUTION ---
# This function rebuilds the EXACT environment used during the training phase in Notebook 4.
def load_exact_notebook_reconstruction(model_path):
    # 1. Define the input layer (RGB format, 224x224 pixels)
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # 2. Preprocessing: Scales pixels back to the range [-1, 1] as expected by MobileNetV2.
    x = tf.keras.layers.Lambda(lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)))(inputs)
    
    # 3. Augmentation placeholders: These must be present so that the saved weights can map to the correct names.
    x = tf.keras.layers.RandomFlip("horizontal")(x)
    x = tf.keras.layers.RandomRotation(0.1)(x)
    
    # 4. Initialize MobileNetV2 (without pre-trained ImageNet weights since we have our own).
    base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    
    # 5. Mirroring Notebook 4 line 85: Force training=True on the base_model.
    # Why? During training, BatchNormalization uses running averages. Forcing training=True here
    # allows us to test if using batch-specific statistics (instance stats) changes the result.
    x = base_model(x, training=True) 
    
    # 6. Add the classification head (Global Pooling -> Dense -> Dropout -> Softmax)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x) # Hidden layer for deep pattern recognition
    x = tf.keras.layers.Dropout(0.3)(x) # Dropout to simulate training environment distribution
    outputs = tf.keras.layers.Dense(4, activation='softmax')(x) # Final 4-class output layer
    
    # 7. Finalize the model object and load the weights from the .h5 file.
    model = tf.keras.Model(inputs, outputs)
    model.load_weights(model_path) # Direct weight injection into the defined layers
    return model

# --- 3. BATCH TESTING CORE ---
# This function finds all .png files in the current folder and runs them through the model.
def test_all(model):
    # Print a header for the results table for clean presentation
    print(f"{'File':20} | {'Prediction':15} | {'Conf'}")
    print("-" * 50)
    
    # 1. Filter the current directory for specific image samples (Normal, COVID, TB, Opacity)
    samples = [f for f in os.listdir('.') if f.endswith('.png') and ('Normal' in f or 'COVID' in f or 'Tuber' in f or 'Lung' in f)]
    
    for f in samples:
        # 2. Preprocessing: Open -> Convert to RGB -> Resize to model dimensions
        img = Image.open(f).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
        
        # 3. COLOR SPACE: Convert RGB (PIL default) to BGR (OpenCV/Training standard)
        img_bgr = np.array(img)[:, :, ::-1]
        
        # 4. INFERENCE: Call the model with training=False (global inference mode).
        # This disables the 'RandomFlip' and 'Dropout' layers for a stable, consistent prediction.
        pred = model(np.expand_dims(img_bgr, axis=0), training=False).numpy()[0]
        
        # 5. Output the result: Class Name and Confidence Percentage
        print(f"{f:20} | {CLASSES[np.argmax(pred)]:15} | {max(pred)*100:6.2f}%")

# Main Execution block
if __name__ == "__main__":
    # Point to the final distributed model file in the models/ folder
    m = load_exact_notebook_reconstruction('models/distributed_medical_model.h5')
    # Trigger the batch test
    test_all(m)
