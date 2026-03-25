import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
import numpy as np
from PIL import Image

CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity']
IMG_SIZE = 224

def load_standard_model(model_path):
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.Lambda(lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)))(inputs)
    x = tf.keras.layers.RandomFlip("horizontal")(x)
    x = tf.keras.layers.RandomRotation(0.1)(x)
    base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    x = base_model(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(4, activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)
    model.load_weights(model_path)
    return model

def test_with_compensation(model, normal_boost=5.0):
    print(f"--- Testing with Normal Boost Factor: {normal_boost} ---")
    print(f"{'File':15} | {'Original Pred':15} | {'Fixed Pred':15} | {'Fixed Conf'}")
    print("-" * 65)
    
    for f in os.listdir('.'):
        if f.endswith('.png') and 'Normal' in f:
            img = Image.open(f).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            img_bgr = np.expand_dims(np.array(img)[:, :, ::-1], axis=0)
            
            # Predict
            probs = model(img_bgr, training=False).numpy()[0]
            orig_class = CLASSES[np.argmax(probs)]
            
            # Apply compensation for Training Class Weights {0:1.0, 1:5.0, 2:5.0, 3:5.0}
            fixed_probs = probs.copy()
            fixed_probs[0] *= normal_boost
            fixed_probs /= fixed_probs.sum() # Re-normalize
            
            fixed_class = CLASSES[np.argmax(fixed_probs)]
            print(f"{f:15} | {orig_class:15} | {fixed_class:15} | {max(fixed_probs)*100:6.2f}%")

if __name__ == "__main__":
    m = load_standard_model('models/distributed_medical_model.h5')
    test_with_compensation(m, normal_boost=12.0) # Using 12.0 based on severe bias seen
