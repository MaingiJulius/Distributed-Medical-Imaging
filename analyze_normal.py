import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
import numpy as np
from PIL import Image

CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity']
IMG_SIZE = 224

def load_model(model_path):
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

def run_test(model, training_flag=False, use_bgr=True):
    print(f"--- Testing (training={training_flag}, use_bgr={use_bgr}) ---")
    results = []
    for f in os.listdir('.'):
        if f.endswith('.png') and 'Normal' in f:
            img = Image.open(f).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            img_data = np.array(img)
            if use_bgr:
                img_data = img_data[:, :, ::-1]
            
            pred = model(np.expand_dims(img_data, axis=0), training=training_flag).numpy()[0]
            pred_class = CLASSES[np.argmax(pred)]
            results.append(pred_class)
            print(f"{f:15} -> {pred_class:15} | Normal Conf: {pred[0]*100:6.2f}%")
    
    unique, counts = np.unique(results, return_counts=True)
    print(f"Summary: {dict(zip(unique, counts))}\n")

if __name__ == "__main__":
    m = load_model('models/distributed_medical_model.h5')
    
    # Hypothesis 1: Standard Inference (BGR, training=False)
    run_test(m, training_flag=False, use_bgr=True)
    
    # Hypothesis 2: Training Mode Inference (BGR, training=True) - Fix for BN drift
    run_test(m, training_flag=True, use_bgr=True)
    
    # Hypothesis 3: RGB Input (training=False) - Just in case training was RGB
    run_test(m, training_flag=False, use_bgr=False)
