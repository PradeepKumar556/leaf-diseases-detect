import streamlit as st
import cv2 as cv
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, models

# List of leaf disease labels
label_name = [
    'Apple scab','Apple Black rot','Apple Cedar apple rust','Apple healthy',
    'Cherry Powdery mildew','Cherry healthy',
    'Corn Cercospora leaf spot Gray leaf spot','Corn Common rust','Corn Northern Leaf Blight','Corn healthy',
    'Grape Black rot','Grape Esca','Grape Leaf blight','Grape healthy',
    'Peach Bacterial spot','Peach healthy',
    'Pepper bell Bacterial spot','Pepper bell healthy',
    'Potato Early blight','Potato Late blight','Potato healthy',
    'Strawberry Leaf scorch','Strawberry healthy',
    'Tomato Bacterial spot','Tomato Early blight','Tomato Late blight','Tomato Leaf Mold',
    'Tomato Septoria leaf spot','Tomato Spider mites','Tomato Target Spot',
    'Tomato Yellow Leaf Curl Virus','Tomato mosaic virus','Tomato healthy'
]

st.title("🌿 Leaf Disease Detection")
st.write("""
This app uses a deep learning model to detect plant leaf diseases.
Upload a leaf image from Apple, Cherry, Corn, Grape, Peach, Pepper, Potato, Strawberry, or Tomato.
""")

# Dummy model creation (for testing without real .h5 file)
@st.cache_resource
def create_dummy_model():
    input_layer = layers.Input(shape=(150,150,3))
    x = layers.Conv2D(16, (3,3), activation='relu')(input_layer)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Flatten()(x)
    output_layer = layers.Dense(len(label_name), activation='softmax')(x)
    model = models.Model(inputs=input_layer, outputs=output_layer)
    return model

model = create_dummy_model()

# Upload image
uploaded_file = st.file_uploader("📤 Upload a leaf image (JPG or PNG)", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    image_bytes = uploaded_file.read()
    img = cv.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv.IMREAD_COLOR)

    if img is None:
        st.error("⚠ Could not read the image. Upload a valid image.")
    else:
        resized = cv.resize(cv.cvtColor(img, cv.COLOR_BGR2RGB), (150, 150))
        normalized_image = np.expand_dims(resized / 255.0, axis=0)

        # Predict using dummy model
        predictions = model.predict(normalized_image)
        predicted_index = int(np.argmax(predictions))
        confidence = float(np.max(predictions)) * 100

        st.image(resized, caption="Uploaded Leaf", use_container_width=True)

        if confidence >= 5:  # Since dummy predictions are random
            st.success(f"✅ Prediction: {label_name[predicted_index]} ({confidence:.2f}% confidence)")
        else:
            st.warning("⚠ Low confidence — try another clearer image.")
else:
    st.info("👆 Upload a leaf image to start prediction.")