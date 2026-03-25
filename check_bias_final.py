import h5py
import numpy as np

model_path = 'models/distributed_medical_model.h5'
try:
    with h5py.File(model_path, 'r') as f:
        # The path we found earlier
        bias_path = 'model_weights/dense_1/sequential/dense_1/bias'
        if bias_path in f:
            bias = np.array(f[bias_path])
            print("Final Layer Biases:", bias)
            print("Softmax of Biases:", np.exp(bias) / np.sum(np.exp(bias)))
        else:
            print("Could not find biases at", bias_path)
except Exception as e:
    print("Error:", e)
