import os
import numpy as np
import tensorflow as tf

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
IMG_SIZE = 224
model_path = 'models/distributed_medical_model.h5'

def preprocess_tf(x):
    return tf.keras.applications.mobilenet_v2.preprocess_input(x.astype('float32'))

base_model = tf.keras.applications.MobileNetV2(input_shape=(224,224,3), include_top=False, weights=None, name="mobilenetv2_1.00_224")
inputs = tf.keras.Input(shape=(224,224,3), name="input_layer")
x = base_model(inputs)
x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
x = tf.keras.layers.Dense(128, activation='relu', name="dense")(x)
x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
outputs = tf.keras.layers.Dense(4, activation='softmax', name="dense_1")(x)
model = tf.keras.Model(inputs, outputs)
model.load_weights(model_path, by_name=True)

print("Testing on All Zeros (Black Image):")
black_img = np.zeros((224, 224, 3), dtype='uint8')
proc_img = preprocess_tf(black_img)
inp = np.expand_dims(proc_img, axis=0)
preds = model.predict(inp, verbose=0)[0]
for i, p in enumerate(preds):
    print(f"  Index {i}: {p*100:.2f}%")
