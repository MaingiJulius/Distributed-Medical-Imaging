import h5py
import numpy as np

model_path = 'models/distributed_medical_model.h5'
try:
    with h5py.File(model_path, 'r') as f:
        print("Keys:", list(f.keys()))
        if 'model_weights' in f:
            weights_grp = f['model_weights']
            for layer_name in weights_grp.keys():
                print(f"\nLayer: {layer_name}")
                layer_content = weights_grp[layer_name]
                
                # Recursively find datasets (which contain the actual weights)
                def print_datasets(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        data = np.array(obj)
                        # Check if it's numerical
                        if np.issubdtype(data.dtype, np.number):
                            print(f"  Dataset: {name}, Shape: {data.shape}, Mean: {np.mean(data):.6f}, Std: {np.std(data):.6f}")
                        else:
                            print(f"  Dataset: {name}, Shape: {data.shape}, Dtype: {data.dtype}")
                
                layer_content.visititems(print_datasets)
except Exception as e:
    print("Error:", e)
