from fastapi import FastAPI, File, UploadFile
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import io

app = FastAPI()

model = load_model("digit_model.h5")


@app.get("/")
def home():
    return {"message": "API is running 🚀"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("L")
    
    image = image.resize((28, 28))
    image = np.array(image) / 255.0
#    image = image.reshape(1, 28, 28)
    image = image.reshape(1, 28, 28,1)

    prediction = model.predict(image)
    digit = int(np.argmax(prediction))


    return {"digit": digit}