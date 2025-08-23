import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2 # OpenCV for image processing

# --- MODEL LOADING ---
# Use st.cache_resource to load the model only once
@st.cache_resource
def load_keras_model():
    """Loads the pre-trained Keras model from the file."""
    try:
        model = tf.keras.models.load_model('mnist_digit_sum_model.keras')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.error("Make sure 'mnist_digit_sum_model.keras' is in the same folder.")
        return None

# --- IMAGE PREPROCESSING ---
def preprocess_image(image):
    """
    Converts the uploaded image to the 28x56 grayscale format
    that the model expects.
    """
    # Convert image to a NumPy array
    img_array = np.array(image)
    
    # Ensure the image is grayscale
    if len(img_array.shape) > 2 and img_array.shape[2] > 1:
        gray_image = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = img_array

    # Invert colors (model was trained on white digits on a black background)
    inverted_image = cv2.bitwise_not(gray_image)
    
    # Resize to the model's expected input size (56 pixels wide, 28 pixels tall)
    resized_image = cv2.resize(inverted_image, (56, 28))
    
    # Normalize pixel values to be between 0 and 1
    normalized_image = resized_image.astype('float32') / 255.0
    
    # Reshape for the model: (1, height, width, channels)
    reshaped_image = np.expand_dims(normalized_image, axis=[0, -1])
    
    return reshaped_image

# --- MAIN APP INTERFACE ---

st.title("🔢 Handwritten Digit Sum Calculator")
st.markdown("Upload an image of two digits written side-by-side.")

# Load the model
model = load_keras_model()

# Create a file uploader widget
uploaded_file = st.file_uploader(
    "Choose your handwritten image...", 
    type=["png", "jpg", "jpeg"]
)

if model is not None and uploaded_file is not None:
    # If a file is uploaded, process it
    image = Image.open(uploaded_file)
    
    # Display the uploaded image
    st.image(image, caption='Your Uploaded Image', use_column_width=True)
    
    with st.spinner('🤖 Model is predicting...'):
        # Preprocess the image and make a prediction
        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)
        pred_A_probs, pred_B_probs = predictions[0], predictions[1]
        
        # Get the final predicted digits and their sum
        pred_A = np.argmax(pred_A_probs)
        pred_B = np.argmax(pred_B_probs)
        pred_sum = pred_A + pred_B

    # Display the results
    st.success("Prediction Complete!")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Digit 1", f"{pred_A}")
    col2.metric("Predicted Digit 2", f"{pred_B}")
    col3.metric("Final Sum", f"{pred_sum}")