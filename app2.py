import streamlit as st
import cv2
import numpy as np
from keras.models import load_model
from keras.losses import MeanSquaredError
from PIL import Image
import os

# Function to load the appropriate model
@st.cache_resource  # Caches the model to avoid reloading for each prediction
def load_cancer_model(selection):
    custom_objects = {'mse': MeanSquaredError()}
    if selection == 'Brain':
        return load_model('CAE_87%_brain_model_18_08.h5', custom_objects=custom_objects)
    elif selection == 'Breast':
        return load_model('CAE_89%_breast_model_18_08.h5', custom_objects=custom_objects)
    elif selection == 'Lungs':
        return load_model('CAE_85%_lungs_model_18_08.h5', custom_objects=custom_objects)
    else:
        return load_model('CAE_98_skin_model_18_08.h5', custom_objects=custom_objects)

# Function to process and predict the uploaded image
def process_image(image, model, threshold):
    image = np.array(image)
    # Convert to LAB color space and resize
    img1 = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    img1 = cv2.resize(img1, (48, 48))
    img1 = img1.astype('float32') / 255.0
    img1 = np.reshape(img1, [1, 48, 48, 3])

    # Predict and calculate MSE
    preds = model.predict(img1)
    mse = np.mean((img1 - preds) ** 2)

    # Determine the label based on the threshold
    label = "Anomalous" if mse > threshold else "Normal"
    color = (255, 0, 0) if mse > threshold else (0, 255, 0)

    # Add label text to the image
    output_image = cv2.putText(
        image.copy(),
        label,
        (15, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2
    )

    return output_image, label, mse

# Streamlit App
def main():
    st.title("Cancer Detection System")
    st.write("Upload an image to detect anomalies.")

    # Sidebar for model selection
    st.sidebar.header("Select Cancer Type")
    cancer_type = st.sidebar.selectbox(
        "Cancer Type",
        ["Brain", "Breast", "Lungs", "Skin"]
    )
    st.sidebar.write(f"You selected: {cancer_type}")

    # Load the selected model
    model = load_cancer_model(cancer_type)

    # Set thresholds for each cancer type
    thresholds = {
        "Brain": 0.01145,
        "Breast": 0.003288,
        "Lungs": 0.005264,
        "Skin": 0.002203
    }
    threshold = thresholds[cancer_type]

    # File uploader
    uploaded_file = st.file_uploader("Upload an image file", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        # Load and display the uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

        # Predict button
        if st.button("Predict"):
            # Process and predict
            output_image, label, mse = process_image(image, model, threshold)

            # Display results
            st.image(output_image, caption=f"Prediction: {label}", use_column_width=True)
            st.write(f"Mean Squared Error (MSE): {mse:.6f}")
            st.success(f"Result: {label}")

if __name__ == "__main__":
    main()
