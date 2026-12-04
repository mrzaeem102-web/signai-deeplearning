import json
import time
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

app = FastAPI(title="SignAI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "signai_model.keras"
LABELS_PATH = "class_names.json"

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH, "r") as f:
        label_map = json.load(f)
    print("SUCCESS: SignAI Model and Labels loaded!")
except Exception as e:
    print(f"ERROR: Could not load model: {e}")
    model = None
    label_map = {}

# --- Real-time Sentence Builder & Smoothing Manager ---
class SignSentenceBuffer:
    def __init__(self, hold_seconds=0.8):
        self.buffer = []
        self.last_prediction = None
        self.last_time = time.time()
        self.hold_seconds = hold_seconds  # Time threshold to confirm a sign

    def process_prediction(self, predicted_label: str):
        current_time = time.time()

        # Unknown or weak signs skip
        if predicted_label == "Unknown":
            return "".join(self.buffer)

        # Update last seen sign time if changed
        if predicted_label != self.last_prediction:
            self.last_prediction = predicted_label
            self.last_time = current_time
        else:
            # If sign held for specified hold_seconds, add to sentence buffer
            if (current_time - self.last_time) >= self.hold_seconds:
                if not self.buffer or self.buffer[-1] != predicted_label:
                    self.buffer.append(predicted_label)
                    self.last_time = current_time  # Reset timer for next sign

        return "".join(self.buffer)

    def clear(self):
        self.buffer = []
        self.last_prediction = None

sentence_buffer = SignSentenceBuffer(hold_seconds=0.8)

class LandmarkInput(BaseModel):
    landmarks: List[float]

@app.get("/")
def home():
    return {"status": "SignAI Backend Online"}

@app.post("/predict")
def predict(data: LandmarkInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    if len(data.landmarks) != 63:
        raise HTTPException(status_code=400, detail="Expected 63 landmark coordinates")

    arr = np.array(data.landmarks, dtype=np.float32).reshape(21, 3)
    wrist = arr[0:1, :]
    normalized = (arr - wrist).reshape(1, 63)

    preds = model.predict(normalized, verbose=0)[0]
    top_idx = str(int(np.argmax(preds)))
    confidence = float(np.max(preds))
    predicted_letter = label_map.get(top_idx, "Unknown")

    # Process smoothed sentence (accumulating confirmed letters)
    current_sentence = sentence_buffer.process_prediction(predicted_letter)

    return {
        "prediction": predicted_letter,
        "confidence": round(confidence * 100, 2),
        "sentence": current_sentence,
        "status": "Success"
    }

@app.post("/reset-sentence")
def reset_sentence():
    sentence_buffer.clear()
    return {"status": "cleared", "sentence": ""}
