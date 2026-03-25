import h5py
import numpy as np

model_path = 'models/distributed_medical_model.h5'
try:
    with h5py.File(model_path, 'r') as f:
        print("Keys:", list(f.keys()))
        if 'model_weights' in f:
            weights = f['model_weights']
            print("\nLayer names in weights:", list(weights.keys()))
            
            for layer_name in ['dense', 'dense_1']:
                if layer_name in weights:
                    print(f"\nInspecting {layer_name}:")
                    layer_grp = weights[layer_name]
                    # In some H5 files, weights are in a sub-group named after the layer
                    if layer_name in layer_grp:
                        layer_grp = layer_grp[layer_name]
                    
                    for weight_name in layer_grp.keys():
                        data = np.array(layer_grp[weight_name])
                        print(f"  {weight_name} shape: {data.shape}")
                        print(f"  {weight_name} mean: {np.mean(data):.6f}, std: {np.std(data):.6f}")
except Exception as e:
    print("Error:", e)
