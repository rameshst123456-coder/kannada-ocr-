from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware   # 👈 ADD THIS
from PIL import Image
import io
import json
import torch

from model import load_models
from preprocess import transform

app = FastAPI()

# 👇 ADD THIS BLOCK RIGHT HERE
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
resnet, swin = load_models()

# Load labels
with open("label.json", encoding="utf-8") as f:
    class_names = json.load(f)

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))

    img = transform(image).unsqueeze(0)

    with torch.no_grad():
        out1 = resnet(img)
        out2 = swin(img)
        outputs = (out1 + out2) / 2

        _, pred = torch.max(outputs, 1)

    return {"prediction": class_names[pred.item()]}