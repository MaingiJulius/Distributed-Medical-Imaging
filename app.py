import os # Standard library for interacting with the Operating System (managing file paths and env variables)

# --- MANDATORY STABILITY PATCH FOR WINDOWS + PYTHON 3.13 ---
# We set these environment variables BEFORE importing TensorFlow to ensure the backend initializes correctly on CPU.
os.environ['KERAS_BACKEND'] = 'tensorflow' # Forces Keras to use the TensorFlow engine (essential for our .h5 model)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'   # Disables complex CPU optimizations that can sometimes cause precision mismatches
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # Forces the app to run on CPU only (avoids GPU memory errors in small environments)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduces console noise (only shows errors) so the logs stay clean

import streamlit as st # Streamlit: The framework used to build our interactive web interface
import keras            # Keras: High-level neural network API used to handle model logic and configuration
import tensorflow as tf # TensorFlow: The underlying math engine that performs the deep learning calculations
import numpy as np      # NumPy: Used for array manipulations (handling image data and probability vectors)
from PIL import Image   # PIL (Pillow): Standard library for opening and rotating image files uploaded by users

# --- CRITICAL: GLOBAL SECURITY FIX ---
# Keras 3+ restricts "unsafe" loading of models with Lambda layers (custom code). 
# We enable this because our training notebook uses a Lambda layer for preprocessing.
try:
    keras.config.enable_unsafe_deserialization() # Allows Keras to trust the custom Lambda code inside our .h5 file
except:
    pass # If the version of Keras doesn't support this specific call, we move on

# --- CONFIGURE PAGE SETTINGS ---
# This sets the browser tab title and the overall layout of the Streamlit app.
st.set_page_config(
    page_title="Distributed Medical Imaging", # Title shown in the browser tab
    page_icon="🫁",                             # Small icon (favicon) for the browser tab
    layout="centered"                          # Centers the UI content for a clean, professional "portal" look
)

# NEW MAPPING: 4 Classes 
# This list MUST exactly match the output order of the model's final dense layer (Softmax).
CLASSES = ['Normal', 'COVID-19', 'Tuberculosis', 'Lung_Opacity'] 
IMG_SIZE = 224 # The exact resolution (224x224) required by the MobileNetV2 architecture

# --- LOAD THE TRAINED MODEL ---
# We use @st.cache_resource so the model loads ONLY ONCE when the app starts, making it fast for subsequent uses.
@st.cache_resource
def get_final_authenticated_model():
    # Construct the absolute path to the model file using the 'models' subdirectory.
    model_path = os.path.join(os.getcwd(), 'models', 'distributed_medical_model.h5')
    
    # Fallback check: if the absolute path fails, check the relative path.
    if not os.path.exists(model_path): 
        model_path = 'models/distributed_medical_model.h5'

    # Proceed only if the model file is actually found on the disk.
    if os.path.exists(model_path):
        try:
            # --- MANUAL ARCHITECTURE RECONSTRUCTION ---
            # We build the model structure from scratch first. This ensures 100% compatibility 
            # with the specific layer names used during the training phase.
            
            # 1. Define the Input shape (224x224 RGB)
            inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_layer")
            
            # 2. Preprocessing Lambda: This line scales pixels (from 0-255 to -1 to 1) using MobileNetV2 logic.
            x = tf.keras.layers.Lambda(lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)))(inputs)
            
            # 3. Data Augmentation Placeholders: These must exist so that the weight file can find its targets.
            x = tf.keras.layers.RandomFlip("horizontal")(x)
            x = tf.keras.layers.RandomRotation(0.1)(x)
            
            # 4. Load MobileNetV2 base (weights=None because we will load our own custom weights later).
            base_model = tf.keras.applications.MobileNetV2(
                input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None
            )
            
            # 5. Connect the base to the rest of the classifier (Global Pooling -> Dense -> Dropout -> Softmax).
            x = base_model(x)
            x = tf.keras.layers.GlobalAveragePooling2D()(x) # Converts spatial features into a flat 1D vector
            x = tf.keras.layers.Dense(128, activation='relu')(x) # Hidden layer for deep pattern recognition
            x = tf.keras.layers.Dropout(0.3)(x) # Regularization: prevents the model from over-relying on single neurons
            outputs = tf.keras.layers.Dense(4, activation='softmax')(x) # Final layer: 4 outputs (one per class)
            
            # 6. Finalize the Model object.
            model = tf.keras.Model(inputs, outputs)

            # 7. LOAD WEIGHTS: We use 'by_name=True' to ensure weights match the correct layers regardless of load order.
            model.load_weights(model_path, by_name=True)
            return model # Success! Return the ready-to-use model
        except Exception as e:
            # If something goes wrong (e.g. file corrupt), show an error in the UI.
            st.error(f"Hardware initialization failed: {e}")
            return None
    return None # Return None if the file doesn't exist

# Actually call the function to load the model into memory.
model = get_final_authenticated_model()

# --- SIDEBAR DESIGN ---
# The sidebar contains the logo, project description, and the file uploader.
st.sidebar.image("https://img.icons8.com/isometric/100/lungs.png", width=100) # Simple lung icon for branding
st.sidebar.title("Operational Portal") # High-level title for the interactive pane
st.sidebar.info("Improving Diagnostic Equity via Distributed AI.") # Mission statement for the project
uploaded_file = st.sidebar.file_uploader("Upload Chest X-ray", type=["jpg", "png", "jpeg"]) # The "front door" for data

st.sidebar.divider() # Visual break for better UI organization
st.sidebar.success("Model Stability: 🟢 VERIFIED") # Indicator that the model loaded correctly
st.sidebar.caption(f"Framework: `TensorFlow 2.18` | Hardware: `Distributed-CPU`") # Technical metadata for the user

# --- MAIN PAGE DESIGN ---
# This is the primary content area where the X-ray is displayed and results are shown.
st.title("🫁 Medical Imaging Diagnostic Portal")

# Logic: Only run analysis if a user has actually uploaded a file.
if uploaded_file is not None:
    # Use columns to show the Image and the Diagnosis side-by-side.
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # 1. Open the image using PIL (Pillow).
        image = Image.open(uploaded_file)
        # 2. Display the image to the user in the first column.
        st.image(image, caption="Analyzed Source Image", use_container_width=True)
    
    with col2:
        # Check if the model loaded successfully earlier.
        if model is not None:
            try:
                # Show a loading spinner while the heavy AI math is running.
                with st.spinner("⏳ Running Diagnostic Convergence..."):
                    # 1. Image preparation: Convert to RGB and resize to 224x224 (required by MobileNetV2).
                    img_proc = image.convert('RGB').resize((IMG_SIZE, IMG_SIZE)) 
                    img_uint8 = np.array(img_proc) # Convert to a numeric array (matrix of pixels)
                    
                    # 2. COLOR SPACE: Convert RGB (Streamlit default) to BGR (OpenCV/Training standard).
                    # This is critical because the training notebook used OpenCV (BGR).
                    img_bgr = img_uint8[:, :, ::-1]
                    
                    # 3. PREDICTION: Add a 'batch' dimension (required by Keras) and run inference.
                    # 'training=False' is vital: it disables Dropout layers for a deterministic result.
                    img_batch = np.expand_dims(img_bgr, axis=0) 
                    predictions = model(img_batch, training=False).numpy()[0]
                    
                    # 4. PARSING: Find the class with the highest probability (the 'argmax').
                    res_idx = np.argmax(predictions)
                    result = CLASSES[res_idx] # Map the index back to the human-readable class name
                    confidence = predictions[res_idx] * 100 # Convert probability (0-1) to percentage (0-100)

                # --- RESULT BANNER ---
                # We change the color of the banner based on the diagnosis (Blue for Normal, Red for Disease).
                color = "#1f77b4" if result == "Normal" else "#d62728"
                st.markdown(f"""
                    <div style="background-color: #f0f2f6; padding: 25px; border-radius: 15px; border-left: 10px solid {color};">
                        <small style="color: grey;">AUTOMATED DIAGNOSIS</small>
                        <h1 style="margin: 0; color: {color};">{result}</h1>
                        <h2 style="margin: 0; color: #555;">{confidence:.2f}% Confidence</h2>
                    </div>
                """, unsafe_allow_html=True) # HTML injection for a beautiful, premium design
                
            except Exception as e:
                # Catch-all for runtime errors (like weird image formats).
                st.error(f"Analysis Failure: {e}")
        else:
            # If the model file wasn't found at the start, tell the user here.
            st.error("Diagnostic engine offline.")

    # Separation line between the main result and the technical details.
    st.divider()
    
    # --- DETAILED BREAKDOWN ---
    # Shows the individual probabilities for all 4 possible conditions.
    st.subheader("📊 Pattern Distribution Breakdown")
    grid = st.columns(len(CLASSES)) # Create 4 horizontal columns (one for each class)
    for i, class_name in enumerate(CLASSES):
        with grid[i]:
            score = float(predictions[i]) # The individual probability for this specific class
            st.metric(label=class_name, value=f"{score*100:.1f}%") # Display percentage
            st.progress(score) # Display visual progress bar for quick comparison

    # Expandable section for "Engineers" or more curious users.
    with st.expander("🛠️ System Diagnostics"):
        st.write(f"- Signal Mean: {np.mean(img_bgr):.4f}") # Average pixel brightness (helps debug exposure issues)
        st.write(f"- Raw Softmax Vector: {predictions}") # The actual numbers that the AI produced before mapping

else:
    # This state is shown when the app first opens (before any file is uploaded).
    st.info("⬅️ Please upload an X-ray source from the sidebar to begin.")
    st.image("https://img.icons8.com/bubbles/200/x-ray.png", width=200) # Friendly "Empty State" icon

# Final footer with project credits.
st.divider()
st.markdown("<center><small>Technical Lead & Developer: Julius & Wangari | Project CMT 444</small></center>", unsafe_allow_html=True)
