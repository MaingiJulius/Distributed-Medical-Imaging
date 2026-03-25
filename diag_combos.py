import os
import numpy as np
import tensorflow as tf
from PIL import Image

# Force CPU to avoid GPU issues
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

IMG_SIZE = 224
CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity']
model_path = 'models/distributed_medical_model.h5'

def preprocess_tf(x):
    return tf.keras.applications.mobilenet_v2.preprocess_input(x.astype('float32'))

def preprocess_simple(x):
    return x.astype('float32') / 255.0

# Reconstruct model (NO AUGMENTATION, NO LAMBDA - just the core)
base_model = tf.keras.applications.MobileNetV2(input_shape=(224,224,3), include_top=False, weights=None, name="mobilenetv2_1.00_224")
inputs = tf.keras.Input(shape=(224,224,3), name="input_layer")
x = base_model(inputs)
x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
x = tf.keras.layers.Dense(128, activation='relu', name="dense")(x)
x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
outputs = tf.keras.layers.Dense(4, activation='softmax', name="dense_1")(x)
model = tf.keras.Model(inputs, outputs)
model.load_weights(model_path, by_name=True)

# Create a dummy test image (ones)
dummy_img = np.ones((224, 224, 3), dtype='uint8') * 128 # Grey image

print("Testing combinations on Grey Image (0-255 Scale):")
for space in ['RGB', 'BGR']:
    for scale_name, scale_func in [('MobileNet ([-1,1])', preprocess_tf), ('Simple ([0,1])', preprocess_simple)]:
        img = dummy_img.copy()
        if space == 'BGR':
            img = img[:, :, ::-1]
        
        proc_img = scale_func(img)
        inp = np.expand_dims(proc_img, axis=0)
        preds = model.predict(inp, verbose=0)[0]
        
        print(f"\nMode: {space}, Scale: {scale_name}")
        for i, class_name in enumerate(CLASSES):
            print(f"  {class_name}: {preds[i]*100:.2f}%")
