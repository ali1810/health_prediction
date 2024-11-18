import streamlit as st
from keras.models import load_model
import cv2
import numpy as np
import os

# Function to load the appropriate model based on selection
def load_cancer_model(selection):
    if selection == 'Brain':
        return load_model('CAE_87%_brain_model_18_08.h5')
    elif selection == 'Breast':
        return load_model('CAE_89%_breast_model_18_08.h5')
    elif selection == 'Lungs':
        return load_model('CAE_85%_lungs_model_18_08.h5')
    else:
        return load_model('CAE_98_skin_model_18_08.h5')

# Function to process the uploaded image
def process_image(image, model, mse_threshold):
    image = cv2.imdecode(np.frombuffer(image.read(), np.uint8), cv2.IMREAD_COLOR)
    img_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    img_resized = cv2.resize(img_lab, (48, 48))
    img_normalized = img_resized.astype('float32') / 255.
    img_input = np.reshape(img_normalized, [1, 48, 48, 3])
    
    preds = model.predict(img_input)
    mse = np.mean((img_input - preds) ** 2)
    label = "Anomalous" if mse > mse_threshold else "Normal"
    color = (255, 0, 0) if mse > mse_threshold else (0, 255, 0)
    
    cv2.putText(image, label, (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 4)
    output_path = "output_image.png"
    cv2.imwrite(output_path, image)
    return output_path, label

# Streamlit app
st.title("Cancer Detection Application")
st.sidebar.header("Select Cancer Type")

# Sidebar selection for cancer type
cancer_types = ['Brain', 'Breast', 'Lungs', 'Skin']
selected_cancer = st.sidebar.selectbox("Cancer Type", cancer_types)

# Display a file uploader
uploaded_file = st.file_uploader("Upload an image for analysis", type=['png', 'jpg', 'jpeg'])

if uploaded_file:
    # Load the corresponding model
    st.write(f"Selected Cancer Type: {selected_cancer}")
    model = load_cancer_model(selected_cancer)
    
    # Define MSE thresholds based on the cancer type
    thresholds = {
        'Brain': 0.01145,
        'Breast': 0.003288,
        'Lungs': 0.005264,
        'Skin': 0.002203
    }
    mse_threshold = thresholds[selected_cancer]
    
    # Process the uploaded image
    output_path, diagnosis = process_image(uploaded_file, model, mse_threshold)
    
    # Display results
    st.image(output_path, caption=f"Diagnosis: {diagnosis}", use_column_width=True)
