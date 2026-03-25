import os # Standard library for directory and file path management
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Level 3: Suppresses all non-critical logs
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # Forces CPU usage for evaluation consistency

import numpy as np # Library for handling the .npy data arrays
import matplotlib.pyplot as plt # Library for generating the confusion matrix visualization
from sklearn.metrics import confusion_matrix, classification_report # Specialized metrics tools
import tensorflow as tf # Core engine for model reconstruction and inference
import keras # High-level API used for security settings

# --- 1. CONFIGURATION ---
CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity'] # Class mapping matching the app and training logic
IMG_SIZE = 224 # Standard input dimensions for MobileNetV2
DATA_DIR = 'data' if os.path.exists('data') else '../data'
MODEL_PATH = 'models/distributed_medical_model.h5' if os.path.exists('models') else '../models/distributed_medical_model.h5'
OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_evaluation():
    print(f"--- Starting High-Precision Evaluation ---")
    
    # SECURITY: Enable custom layer loading for models containing Lambda operations
    try:
        keras.config.enable_unsafe_deserialization()
    except:
        pass
        
    # --- 2. LOAD DATASET ---
    try:
        X = np.load(os.path.join(DATA_DIR, 'X_processed.npy')) # Shape: [N, 224, 224, 3] (uint8 BGR)
        y = np.load(os.path.join(DATA_DIR, 'y_processed.npy')) # Shape: [N, 4] (One-Hot)
        print(f"Dataset Loaded: {X.shape[0]} samples found.")
    except Exception as e:
        print(f"Error: Data files not found in {DATA_DIR}. Please check the path. ({e})")
        return

    # --- 3. RECONSTRUCT ARCHITECTURE ---
    # We rebuild the model layers manually to ensure the Lambda layer is correctly applied to the raw pixels.
    # This prevents the "NotImplementedError" and ensures weights load into the correct slots.
    try:
        print("Reconstructing architecture and loading medical weights...")
        inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_layer")
        
        # PREPROCESSING: Scale 0-255 pixels -> [-1, 1] range. This must match the training notebook 1:1.
        x = tf.keras.layers.Lambda(lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)))(inputs)
        
        # AUGMENTATION: Placeholders to match the .h5 file's internal layer names.
        x = tf.keras.layers.RandomFlip("horizontal")(x)
        x = tf.keras.layers.RandomRotation(0.1)(x)
        
        # BASE: MobileNetV2 feature extractor
        base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
        x = base_model(x)
        
        # HEAD: Recognition layers
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        outputs = tf.keras.layers.Dense(4, activation='softmax')(x)
        
        model = tf.keras.Model(inputs, outputs)
        model.load_weights(MODEL_PATH, by_name=True) # Load binary weights into the reconstructed skeleton
        print("Model state: STABLE")
    except Exception as e:
        print(f"Critical Failure: Model could not be reconstructed. ({e})")
        return

    # --- 4. GENERATE PREDICTIONS ---
    print("Generating diagnostic predictions...")
    # training=False is CRITICAL: It disables Dropout and ensures deterministic clinical results.
    # We use model.predict() or just model() call. 
    y_pred_probs = model.predict(X, batch_size=32, verbose=1) 
    y_pred = np.argmax(y_pred_probs, axis=1) # Highest probability index
    y_true = np.argmax(y, axis=1) if y.ndim > 1 else y # Ground truth index

    # --- 5. VISUALIZATION AND REPORTING ---
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    im = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Greens)
    plt.colorbar(im)
    tick_marks = np.arange(len(CLASSES))
    plt.xticks(tick_marks, CLASSES, rotation=45)
    plt.yticks(tick_marks, CLASSES)
    
    # Annotate counts inside the confusion matrix cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max()/2. else "black")
    
    plt.title('Final 4-Class Diagnostic Performance')
    plt.ylabel('True Medical Label')
    plt.xlabel('Predicted AI Label')
    plt.tight_layout()
    
    cm_path = os.path.join(OUTPUT_DIR, 'final_confusion_matrix.png')
    plt.savefig(cm_path)
    print(f"\nStatistical Visualization saved to {cm_path}")

    # Final Classification Metrics
    print("\n" + "="*40)
    print("   CLINICAL CLASSIFICATION REPORT")
    print("="*40)
    report = classification_report(y_true, y_pred, target_names=CLASSES)
    print(report)
    
    report_path = os.path.join(OUTPUT_DIR, 'final_evaluation_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Detailed Report saved to {report_path}")

if __name__ == "__main__":
    run_evaluation()

# Standard Python boilerplate: Only run 'run_evaluation' if the script is executed directly.
if __name__ == "__main__":
    run_evaluation()
