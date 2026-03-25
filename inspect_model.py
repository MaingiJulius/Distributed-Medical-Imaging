import os # Standard library for environment variable control
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Suppress non-essential TensorFlow logs
import tensorflow as tf # Core framework for model loading

# This function provides a deep look into the .h5 binary to see what's actually inside.
def inspect_h5(path):
    print(f"Inspecting: {path}")
    try:
        # SECURITY: Keras 3+ requires explicit permission to load files with custom code
        import keras
        try:
            keras.config.enable_unsafe_deserialization()
        except:
            pass # Fallback for older Keras versions
            
        # Load the model without compiling (we only want to see the structure, not train it)
        model = tf.keras.models.load_model(path, compile=False)
        
        # 1. STRUCTURAL OVERVIEW: Prints the table of layers, param counts, and output shapes
        print("\n--- Model Summary ---")
        model.summary()
        
        # 2. METADATA DEPTH-CHARGE: Look at internal node connections
        print("\n--- Layer Details ---")
        for layer in model.layers:
            print(f"Layer: {layer.name}")
            # Identify if this layer is a 'Functional' container (like the MobileNetV2 base)
            if hasattr(layer, 'functional'):
                print(f"  Functional: {layer.functional}")
            
            # INSPECTION CRITICAL: Check if 'training=True' was baked into the calling nodes.
            # This is why the 'Normal' class was originally failing - the base model 
            # was sometimes hardcoded to stay in 'training' mode even during inference.
            if isinstance(layer, tf.keras.Model) or isinstance(layer, tf.keras.layers.Layer):
                try:
                    # _inbound_nodes: Accesses the private Keras metadata for layer connectivity
                    for node in layer._inbound_nodes:
                        # call_args: Prints whether 'training' was set to True, False, or None
                        print(f"  Inbound Node Call Args: {node.call_args}")
                except:
                    pass

    except Exception as e:
        # Catch errors like 'File Not Found' or 'Invalid H5 Format'
        print(f"Error inspecting model: {e}")

# Entry point: Point to the final model folder
if __name__ == "__main__":
    inspect_h5('models/distributed_medical_model.h5')
