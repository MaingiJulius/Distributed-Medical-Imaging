import h5py
import numpy as np

model_path = 'models/distributed_medical_model.h5'
try:
    with h5py.File(model_path, 'r') as f:
        print("Checking weights structure...")
        # Keras 2/3 h5 structure: model_weights/layer_name/layer_name/kernel:0
        if 'model_weights' in f:
            mw = f['model_weights']
            for layer_name in mw.keys():
                if 'dense' in layer_name.lower():
                    print(f"\nLooking into layer: {layer_name}")
                    l_grp = mw[layer_name]
                    # Sometimes there's another level of grouping
                    for sub_key in l_grp.keys():
                        sub_obj = l_grp[sub_key]
                        if isinstance(sub_obj, h5py.Group):
                            for var_key in sub_obj.keys():
                                var_obj = sub_obj[var_key]
                                if 'kernel' in var_key:
                                    print(f"  {var_key} shape: {var_obj.shape}")
                        elif isinstance(sub_obj, h5py.Dataset):
                            if 'kernel' in sub_key:
                                print(f"  {sub_key} shape: {sub_obj.shape}")
except Exception as e:
    print("Error:", e)
