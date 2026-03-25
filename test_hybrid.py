import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
import numpy as np
from PIL import Image

CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity']
IMG_SIZE = 224

def load_hybrid_model(model_path):
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.Lambda(lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)))(inputs)
    
    # These will be INACTIVE at inference because of training=False global flag
    x = tf.keras.layers.RandomFlip("horizontal")(x)
    x = tf.keras.layers.RandomRotation(0.1)(x)
    
    base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    
    # HARDCODED training=True to match Notebook 4 line 85 exactly
    x = base_model(x, training=True) 
    
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(4, activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)
    
    model.load_weights(model_path)
    return model

def test_samples(model):
    print(f"{'File':20} | {'Prediction':15} | {'Conf'}")
    print("-" * 50)
    samples = ['Normal-10.png', 'COVID-4.png', 'Tuberculosis-6.png', 'Lung_Opacity-1.png']
    for f in samples:
        if not os.path.exists(f): continue
        img = Image.open(f).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
        img_bgr = np.array(img)[:, :, ::-1]
        
        # Globally calling with training=False
        pred = model(np.expand_dims(img_bgr, axis=0), training=False).numpy()[0]
        print(f"{f:20} | {CLASSES[np.argmax(pred)]:15} | {max(pred)*100:6.2f}%")

if __name__ == "__main__":
    m = load_hybrid_model('models/distributed_medical_model.h5')
    test_samples(m)
