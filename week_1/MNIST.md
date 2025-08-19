# Adding Two Digits from MNIST

## Problem Statement

**Objective:**  
Develop a machine learning model that can **identify two handwritten digits in a single image and compute their sum**. This is a customized extension of the classic MNIST digit recognition problem.

**Dataset:**

- Base: **MNIST dataset** of handwritten digits (0–9), consisting of 28x28 grayscale images.
- Customization: Two MNIST digit images are combined into **one image** (side by side or stacked).
- Label: The **sum of the two digits**.

**Input:**  
A single image containing **two handwritten digits** combined into one frame.

**Output:**  
A single integer representing the **sum of the two digits** in the image.

**Tasks:**

1. **Image preprocessing:** Combine two digits to form one image suitable for model input.
2. **Digit identification:** Recognize the individual digits in the image.
3. **Summation:** Compute the sum of the two recognized digits.

**Challenges:**

- Correctly separating or identifying the two digits in a single image.
- Ensuring the model generalizes to any pair of digits (0–9).
- Handling variations in handwriting style, digit positioning, and spacing.

**Potential Approaches:**

1. **Two-branch CNN model:**
   - Each branch predicts one digit from the combined image.
   - Sum the two predictions for the final output.
2. **Direct regression model:**
   - Treat the problem as regression.
   - Input the combined image and output the sum directly.

**Evaluation Metrics:**

- **Accuracy of sum prediction:** Percentage of correctly predicted sums.
- **Digit-wise accuracy (optional):** Accuracy of predicting each individual digit.

**Significance:**  
This problem extends classical MNIST digit recognition to a **multi-digit recognition and arithmetic task**, making it suitable for testing models’ ability to handle more complex image-based reasoning.
