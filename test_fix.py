import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
import numpy as np
from PIL import Image

CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity']
IMG_SIZE = 224

def load_inference_model(model_path):
    # No RandomFlip or RandomRotation for inference!
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.Lambda(lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)))(inputs)
    
    base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    x = base_model(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(4, activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)
    
    # Load weights with by_name=True to skip augmentation layers if they were in the original
    model.load_weights(model_path, by_name=True, skip_mismatch=True)
    return model

def test_folder(model):
    print(f"{'File':15} | {'Pred':15} | {'Conf'}")
    print("-" * 40)
    for f in os.listdir('.'):
        if f.endswith('.png'):
            img = Image.open(f).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            img_bgr = np.array(img)[:, :, ::-1]
            
            # Using training=True to solve the BN drift issue
            pred = model(np.expand_dims(img_bgr, axis=0), training=True).numpy()[0]
            print(f"{f:15} | {CLASSES[np.argmax(pred)]:15} | {max(pred)*100:6.2f}%")

if __name__ == "__main__":
    m = load_inference_model('models/distributed_medical_model.h5')
    test_folder(m)
