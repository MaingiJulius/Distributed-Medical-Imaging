import tensorflow as tf
import os

model_path = 'models/distributed_medical_model.h5'
if os.path.exists(model_path):
    try:
        # Load model using keras
        # We might need the custom objects or just load as layers
        model = tf.keras.models.load_model(model_path, compile=False)
        model.summary()
        for layer in model.layers:
            if 'dense' in layer.name.lower():
                weights = layer.get_weights()
                if weights:
                    print(f"Layer {layer.name} weights shape: {[w.shape for w in weights]}")
    except Exception as e:
        print("Error loading model:", e)
        # Try h5py as fallback to see the structure
        import h5py
        with h5py.File(model_path, 'r') as f:
            def print_attrs(name, obj):
                if isinstance(obj, h5py.Dataset):
                    print(f"Dataset: {name}, Shape: {obj.shape}")
            f.visititems(print_attrs)
else:
    print("Model not found")
