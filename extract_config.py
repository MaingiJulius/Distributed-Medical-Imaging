import h5py
import json

model_path = 'models/distributed_medical_model.h5'
try:
    with h5py.File(model_path, 'r') as f:
        if 'model_config' in f.attrs:
            config = f.attrs['model_config']
            if isinstance(config, bytes):
                config = config.decode('utf-8')
            
            # Print specifically the lambda layer config
            config_dict = json.loads(config)
            layers = config_dict.get('config', {}).get('layers', [])
            for layer in layers:
                if layer.get('class_name') == 'Lambda':
                    print("Lambda Layer Config:")
                    print(json.dumps(layer, indent=2))
                if 'layers' in layer.get('config', {}): # Nested sequential/functional
                    for sublayer in layer['config']['layers']:
                        if sublayer.get('class_name') == 'Lambda':
                            print("Nested Lambda Layer Config:")
                            print(json.dumps(sublayer, indent=2))
except Exception as e:
    print("Error reading config:", e)
