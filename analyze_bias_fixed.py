import h5py # Library for interacting with .h5 (Hierarchical Data Format) files
import numpy as np # Library for high-performance mathematical and array operations

# Path to the clinical model we want to audit for statistical bias
model_path = 'models/distributed_medical_model.h5'
try:
    with h5py.File(model_path, 'r') as f:
        # 1. NAVIGATION: Drill down into the specific layer that makes the final decision.
        # Access: model_weights -> dense_1 (The 4-class output layer)
        weights_grp = f['model_weights']['dense_1']
        
        # 2. KEY EXTRACTION: Some models have nested names; we handle both flat and nested structures.
        target = weights_grp
        if 'dense_1' in target:
            target = target['dense_1']
            
        # kernel: The 'Knowledge' (Connections between neurons)
        # bias: The 'Starting Preference' (What the model thinks before seeing pixels)
        kernel = np.array(target['kernel'])
        bias = np.array(target['bias'])
        
        print("Final Output Layer (dense_1):")
        print(f"Kernel Shape: {kernel.shape}")
        print(f"Bias: {bias}")
        
        # 3. BIAS AUDIT: Calculating the "Baseline Probability"
        # If we gave the model a completely black image (zeros), it would use these Biases 
        # to make a guess. We use the Softmax function to turn those Biases into percentages.
        def softmax(x):
            # Softmax shifts values into a range [0, 1] that sums to 100%
            e_x = np.exp(x - np.max(x)) # Subtraction prevents numerical overflow
            return e_x / e_x.sum()
        
        probs = softmax(bias)
        print("\nPredicted Probs if Input was Zero (Softmax of Bias):")
        
        # 4. CLASS MAPPING AUDIT: We test which mapping aligns with the model's favoritism. 
        # In this project, if 'Normal' has the highest bias, it explains the "Normal Bias" bug.
        orders = [
            ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity'],
            ['COVID-19', 'Lung_Opacity', 'Normal', 'Tuberculosis']
        ]
        
        for order in orders:
            print(f"\nIf Order is {order}:")
            for i, class_name in enumerate(order):
                # Print the baseline certainty for each disease category
                print(f"  {class_name}: {probs[i]*100:.2f}%")
except Exception as e:
    # Handle cases where the model file is busy or the layer name 'dense_1' changed
    print("Error:", e)
