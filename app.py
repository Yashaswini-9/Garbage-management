import streamlit as st
from PIL import Image
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the trained model
MODEL_PATH = 'garbage_classifier.h5'
model = tf.keras.models.load_model(MODEL_PATH)

# Define class labels
class_names = ['battery', 'biological', 'cardboard', 'clothes', 'glass', 
               'metal', 'paper', 'plastic', 'shoes', 'trash']

st.set_page_config(page_title="Garbage Classifier", layout="centered")

st.title("🗑️ Garbage Classification App")
st.write("Upload an image of waste and get its predicted category with live analytics!")

# Initialize session state to track predictions
if 'prediction_counts' not in st.session_state:
    st.session_state.prediction_counts = {label: 0 for label in class_names}

# File uploader
uploaded_file = st.file_uploader("📂 Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    resized_image = image.resize((224, 224))
    st.image(image, caption="📷 Uploaded Image", use_container_width=True)

    if st.button("🔍 Classify"):
        img_array = np.array(resized_image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        predicted_class = class_names[predicted_index]
        confidence = predictions[0][predicted_index] * 100

        # Update session state analytics
        st.session_state.prediction_counts[predicted_class] += 1

        # Show result
        st.success(f"🧠 Predicted Class: **{predicted_class}**")
        st.info(f"Confidence: **{confidence:.2f}%**")

# ----------------------------------
# 📊 Show Analytics
# ----------------------------------
st.markdown("---")
st.subheader("📈 Prediction Analytics (This Session)")

# Convert to DataFrame for visualization
df_stats = pd.DataFrame.from_dict(st.session_state.prediction_counts, orient='index', columns=['Count'])
df_stats = df_stats[df_stats['Count'] > 0]  # Remove unused

if not df_stats.empty:
    # Bar chart
    st.bar_chart(df_stats)

    # Pie chart using matplotlib
    fig, ax = plt.subplots()
    ax.pie(df_stats['Count'], labels=df_stats.index, autopct='%1.1f%%', startangle=90)
    ax.axis('equal')
    st.pyplot(fig)
else:
    st.write("No predictions made yet.")
