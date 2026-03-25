import h5py # Library used to interact with .h5 files (Hierarchical Data Format)
import json # Used to parse and modify the internal model configuration string

# Define the source (unclean) and destination (optimized) model paths
src = 'models/distributed_medical_model.h5'
dst = 'models/cleaned_medical_model.h5'

print(f"Cleaning {src}...")

try:
    # 1. Open the original model in READ mode and the new file in WRITE mode
    with h5py.File(src, 'r') as f_in:
        with h5py.File(dst, 'w') as f_out:
            # 2. METADATA CLONING: Copy all top-level attributes (Keras version, training config, etc.)
            for attr_name in f_in.attrs:
                f_out.attrs[attr_name] = f_in.attrs[attr_name]
            
            # 3. STRUCTURE CLONING: Copy all groups (optimizer state, etc.) EXCEPT pure weights
            for name in f_in:
                if name != 'model_weights':
                    f_in.copy(name, f_out)
            
            # 4. WEIGHT FILTERING: Create a new weights group to selectively copy data
            weights_in = f_in['model_weights']
            weights_out = f_out.create_group('model_weights')
            for layer_name in weights_in:
                # Skip the 'lambda' and 'random' layers because they have no learnable weights.
                # Removing them stops Keras from complaining about "Unknown layers" during load.
                if layer_name not in ['lambda', 'random_flip', 'random_rotation']:
                    weights_in.copy(layer_name, weights_out)
            
            # 5. CONFIGURATION SURGERY: Modify the 'model_config' attribute for Keras compatibility
            if 'model_config' in f_out.attrs:
                config_str = f_out.attrs['model_config']
                # Ensure the config is in string format (handle byte-string conversion)
                if isinstance(config_str, bytes):
                    config_str = config_str.decode('utf-8')
                
                # Load the JSON definition of the network layers
                config = json.loads(config_str)
                # The layers are in config['config']['layers']
                layers = config['config']['layers']
                
                # We need to bridge the gap left by removing layers!
                new_layers = []
                input_layer_name = layers[0]['name']
                last_safe_layer = input_layer_name
                
                for layer in layers:
                    # If it's one of the "unsafe/custom" layers, ignore it (Strip it)
                    if layer['class_name'] in ['Lambda', 'RandomFlip', 'RandomRotation']:
                        print(f"  Stripping {layer['name']} ({layer['class_name']})")
                        continue
                    
                    # LINK REPAIR: If 'inbound_nodes' pointed to a stripped layer, 
                    # rewire them to point back to the previous stable layer (usually Input).
                    if 'inbound_nodes' in layer and layer['inbound_nodes']:
                        for node in layer['inbound_nodes']:
                            for connection in node:
                                if connection[0] in ['lambda', 'random_flip', 'random_rotation']:
                                    connection[0] = last_safe_layer
                    
                    new_layers.append(layer)
                    last_safe_layer = layer['name'] # Keep track of who the new "parent" is
                
                # Update the config dict and write it back as a UTF-8 encoded string
                config['config']['layers'] = new_layers
                f_out.attrs['model_config'] = json.dumps(config).encode('utf-8')

    print(f"Successfully created {dst}")
except Exception as e:
    # Print clear error if H5 format is locked or corrupted
    print(f"Error: {e}")
