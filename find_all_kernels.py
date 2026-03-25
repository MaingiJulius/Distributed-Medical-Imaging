import h5py
import numpy as np

def find_dense_info(name, obj):
    if isinstance(obj, h5py.Dataset) and 'kernel' in name:
        data = np.array(obj)
        print(f"Found Kernel: {name}, Shape: {data.shape}")

model_path = 'models/distributed_medical_model.h5'
try:
    with h5py.File(model_path, 'r') as f:
        print("Searching all kernels in the H5 file...")
        f['model_weights'].visititems(find_dense_info)
except Exception as e:
    print("Error:", e)
