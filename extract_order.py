import h5py
import json

model_path = 'models/distributed_medical_model.h5'
try:
    with h5py.File(model_path, 'r') as f:
        if 'model_config' in f.attrs:
            config = f.attrs['model_config']
            if isinstance(config, bytes):
                config = config.decode('utf-8')
            
            config_dict = json.loads(config)
            # Find the layers in the config
            layers = config_dict.get('config', {}).get('layers', [])
            print("Topological Layer Order:")
            for i, layer in enumerate(layers):
                class_name = layer.get('class_name')
                layer_config = layer.get('config', {})
                name = layer_config.get('name')
                print(f"{i}: {class_name} (name: {name})")
                if name == 'dense':
                    print(f"  - Units: {layer_config.get('units')}")
            
            # Check the last layer's units
            last_layer = layers[-1]
            if last_layer.get('class_name') == 'Dense':
                print(f"\nFinal layer units: {last_layer.get('config', {}).get('units')}")
except Exception as e:
    print("Error reading config:", e)
