import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0' # Show EVERYTHING
import tensorflow as tf
print("TensorFlow Version:", tf.__version__)
try:
    print("Attempting to load model...")
    model = tf.keras.models.load_model('models/distributed_medical_model.h5', safe_mode=False)
    print("✅ Model loaded successfully!")
    print("Model Input Shape:", model.input_shape)
except Exception as e:
    print("❌ Error loading model:", e)
