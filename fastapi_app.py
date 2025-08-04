from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
import numpy as np
from PIL import Image
import tensorflow as tf
import io
import matplotlib.pyplot as plt

app = FastAPI()

# Load model
MODEL_PATH = "garbage_classifier.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Class labels
class_names = ['battery', 'biological', 'cardboard', 'clothes', 'glass', 
               'metal', 'paper', 'plastic', 'shoes', 'trash']

# ✅ Track prediction stats
prediction_stats = {label: 0 for label in class_names}

@app.get("/")
def read_root():
    return {"message": "Garbage Classification API is running!"}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image = image.resize((224, 224))

        # Preprocess
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[0][predicted_index])

        # ✅ Update prediction stats
        prediction_stats[predicted_class] += 1

        return JSONResponse(content={
            "predicted_class": predicted_class,
            "confidence": round(confidence * 100, 2)
        })

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# ✅ NEW: Endpoint to return prediction stats chart
@app.get("/stats/plot")
def get_prediction_chart():
    try:
        # Create a bar chart
        fig, ax = plt.subplots()
        labels = list(prediction_stats.keys())
        values = list(prediction_stats.values())

        ax.bar(labels, values, color='orange')
        ax.set_title("Predicted Class Distribution")
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        plt.xticks(rotation=45)

        # Save plot to a bytes buffer
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format='png')
        buf.seek(0)

        return StreamingResponse(buf, media_type="image/png")

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
