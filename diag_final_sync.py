import os
import numpy as np
import tensorflow as tf
import cv2

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
IMG_SIZE = 224
model_path = 'models/distributed_medical_model.h5'

# Reconstruct Model
base_model = tf.keras.applications.MobileNetV2(input_shape=(224,224,3), include_top=False, weights=None, name="mobilenetv2_1.00_224")
inputs = tf.keras.Input(shape=(224,224,3), name="input_layer")
x = base_model(inputs)
x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
x = tf.keras.layers.Dense(128, activation='relu', name="dense")(x)
x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
outputs = tf.keras.layers.Dense(4, activation='softmax', name="dense_1")(x)
model = tf.keras.Model(inputs, outputs)

# SURGICAL INJECTION (exactly as in app.py)
import h5py
with h5py.File(model_path, 'r') as f:
    w_grp = f['model_weights']
    model.load_weights(model_path, by_name=True)
    mappings = {'dense': 'dense/sequential/dense', 'dense_1': 'dense_1/sequential/dense_1'}
    for layer_name, h5_path in mappings.items():
        if h5_path in w_grp:
            layer = model.get_layer(layer_name)
            obj = w_grp[h5_path]
            kernel = np.array(obj['kernel'])
            bias = np.array(obj['bias'])
            layer.set_weights([kernel, bias])

def test_combo(name, img_uint8, scale_fn):
    proc = scale_fn(img_uint8)
    inp = np.expand_dims(proc, axis=0)
    preds = model.predict(inp, verbose=0)[0]
    print(f"Results for {name}:")
    for i, p in enumerate(preds):
        print(f"  Index {i}: {p*100:.2f}%")

print("--- DIAGNOSTIC DATA TEST (BGR vs RGB, [0,1] vs [-1,1]) ---")

# Grey Image
grey_img = np.ones((224, 224, 3), dtype='uint8') * 128

test_combo("RGB, [0, 1]", grey_img, lambda x: x.astype('float32') / 255.0)
test_combo("BGR, [0, 1]", grey_img, lambda x: x.astype('float32') / 255.0) # Grey is same in BGR
test_combo("RGB, [-1, 1]", grey_img, lambda x: (x.astype('float32') / 127.5) - 1.0)
