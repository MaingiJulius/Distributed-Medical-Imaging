import os
import numpy as np
import tensorflow as tf

# Force CPU
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

IMG_SIZE = 224
model_path = 'models/distributed_medical_model.h5'

def preprocess_input_manual(x):
    return tf.keras.applications.mobilenet_v2.preprocess_input(x.astype('float32'))

# Use the same functional reconstruction as app.py
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_layer")
base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None, name="mobilenetv2_1.00_224")
x = base_model(inputs)
x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
x = tf.keras.layers.Dense(128, activation='relu', name="dense")(x)
x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
outputs = tf.keras.layers.Dense(4, activation='softmax', name="dense_1")(x)
model = tf.keras.Model(inputs, outputs)

try:
    model.load_weights(model_path, by_name=True)
    print("Model weights loaded successfully.")
    
    # Access the final layer weights
    dense_1 = model.get_layer('dense_1')
    weights = dense_1.get_weights() # [kernel, bias]
    bias = weights[1]
    
    print("\nFinal Output Layer (dense_1) Bias:")
    print(bias)
    
    def softmax(x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()
    
    probs = softmax(bias)
    print("\nPredicted Probs if Input was Zero (Softmax of Bias):")
    CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity']
    for i, class_name in enumerate(CLASSES):
        print(f"  {class_name}: {probs[i]*100:.2f}%")
        
except Exception as e:
    print("Error:", e)
