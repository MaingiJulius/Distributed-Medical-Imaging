import h5py

model_path = 'models/distributed_medical_model.h5'
try:
    with h5py.File(model_path, 'r') as f:
        print("Keys in H5:", list(f.keys()))
        if 'model_weights' in f:
            print("\nLayer names in model_weights:")
            print(list(f['model_weights'].keys()))
        
        # Check if there's a model_config
        if 'model_config' in f.attrs:
            print("\nModel Config found (JSON format)")
            # print(f.attrs['model_config']) # Might be too long
except Exception as e:
    print("Error reading H5:", e)
