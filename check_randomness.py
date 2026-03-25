import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
import numpy as np
from PIL import Image

CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity']
IMG_SIZE = 224

def load_with_augmentations(model_path):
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

if __name__ == "__main__":
    m = load_with_augmentations('models/distributed_medical_model.h5')
    img = Image.open('Normal-4.png').convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    img_bgr = np.expand_dims(np.array(img)[:, :, ::-1], axis=0)
    
    print("Testing for randomness (training=False)...")
    first_pred = None
    for i in range(5):
        pred = m(img_bgr, training=False).numpy()[0]
        if first_pred is None:
            first_pred = pred
        else:
            diff = np.abs(first_pred - pred).sum()
            if diff > 1e-5:
                print(f"Run {i}: STOCHASTIC BEHAVIOR DETECTED! (Diff: {diff})")
            else:
                print(f"Run {i}: Deterministic.")
