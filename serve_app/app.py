import sys
import os
import io
import torch
import torchvision.transforms as transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

#
from fl_sim.model import create_model

app = FastAPI()

MODELPATH = "model.pt"
DEVICE = torch.device("cpu")  # Change to cuda if available and desired

print("Loading model...")
ckpt = torch.load(MODELPATH, map_location=DEVICE)
model = create_model(num_classes=10)
model.load_state_dict(ckpt['state_dict'])
model.to(DEVICE)
model.eval()
print("Model loaded.")

# Image preprocessing identical to training
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                         std=(0.2470, 0.2435, 0.2616))
])

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=415, detail="Unsupported file type.")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.nn.functional.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)
        class_id = int(pred.item())
        confidence = float(conf.item())

    return JSONResponse(content={"class_id": class_id, "confidence": confidence})



@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Model Inference</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 2em; }
            #result { margin-top: 1em; font-weight: bold; }
        </style>
    </head>
    <body>
        <h2>Upload an Image for Prediction</h2>
        <input type="file" id="imageInput" accept="image/*"/>
        <button onclick="uploadAndPredict()">Predict</button>
        <div id="result"></div>

        <script>
        async function uploadAndPredict() {
            const input = document.getElementById("imageInput");
            if (input.files.length === 0) {
                alert("Please select an image file.");
                return;
            }
            const file = input.files[0];

            const formData = new FormData();
            formData.append("file", file);

            document.getElementById("result").textContent = "Loading...";

            try {
                const response = await fetch("/predict", {
                    method: "POST",
                    body: formData
                });
                if (!response.ok) {
                    const error = await response.text();
                    document.getElementById("result").textContent = "Error: " + error;
                    return;
                }
                const data = await response.json();
                document.getElementById("result").textContent =
                    `Prediction: Class ${data.class_id}, Confidence: ${(data.confidence * 100).toFixed(2)}%`;
            } catch (err) {
                document.getElementById("result").textContent = "Error: " + err.message;
            }
        }
        </script>
    </body>
    </html>
    """
