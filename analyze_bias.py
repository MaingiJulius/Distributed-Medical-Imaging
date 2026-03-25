import h5py
import numpy as np

model_path = 'models/distributed_medical_model.h5'
try:
    with h5py.File(model_path, 'r') as f:
        weights = f['model_weights']['dense_1']['dense_1']
        kernel = np.array(weights['kernel'])
        bias = np.array(weights['bias'])
        
        print("Final Output Layer (dense_1):")
        print(f"Kernel Shape: {kernel.shape}")
        print(f"Bias: {bias}")
        
        # Calculate mean prediction for a zero-activation input
        # sigmoid(0*W + b) -> softmax(b)
        def softmax(x):
            e_x = np.exp(x - np.max(x))
            return e_x / e_x.sum()
        
        probs = softmax(bias)
        print("\nPredicted Probs if Input was Zero (Softmax of Bias):")
        CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity']
        for i, class_name in enumerate(CLASSES):
            print(f"  {class_name}: {probs[i]*100:.2f}%")
except Exception as e:
    print("Error:", e)
