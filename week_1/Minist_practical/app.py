import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# Load trained MNIST digit classifier
digit_model = load_model("mnist_digit_model.h5")

st.title("Handwritten Two-Digit Adder")
st.write("Upload an image of two handwritten digits (side by side), and I'll predict each digit and their sum!")

# File uploader
uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

def preprocess_digit(digit_img):
    # Threshold (binary inversion so digits are white on black)
    _, th = cv2.threshold(digit_img, 128, 255, cv2.THRESH_BINARY_INV)

    # Find bounding box of digit
    x, y, w, h = cv2.boundingRect(th)

    # Crop digit
    digit = th[y:y+h, x:x+w]

    # Resize keeping aspect ratio (fit into 20x20)
    h, w = digit.shape
    if h > w:
        new_h = 20
        new_w = int(w * (20.0 / h))
    else:
        new_w = 20
        new_h = int(h * (20.0 / w))
    digit_resized = cv2.resize(digit, (new_w, new_h))

    # Put digit in 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = digit_resized

    # Normalize and reshape
    canvas = canvas.astype("float32") / 255.0
    return canvas.reshape(1, 28, 28, 1)

if uploaded_file is not None:
    # Read image
    image = Image.open(uploaded_file).convert("L")  # grayscale
    img = np.array(image)

    # Resize to fixed size (28x56 for two digits side by side)
    img_resized = cv2.resize(img, (56, 28))

    # Split into left and right digit
    left_digit = img_resized[:, :28]
    right_digit = img_resized[:, 28:]

    # Predict
    left_pred = np.argmax(digit_model.predict(preprocess_digit(left_digit)))
    right_pred = np.argmax(digit_model.predict(preprocess_digit(right_digit)))

    # Compute sum
    final_sum = left_pred + right_pred

    # Show uploaded image
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Show results
    st.subheader(f"Predicted Digit 1: {left_pred}")
    st.subheader(f"Predicted Digit 2: {right_pred}")
    st.subheader(f"Final Sum: {final_sum}")
