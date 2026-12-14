import io
import json
import logging
import re
import uuid
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

from model import DigitNet

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR / "digit_gru.pt"
FEEDBACK_DIR = BASE_DIR / "feedback"
FEEDBACK_IMAGES = FEEDBACK_DIR / "images"
FEEDBACK_INDEX = FEEDBACK_DIR / "labels.jsonl"

HEIGHT = 64
BLANK = 10
device = torch.device("cpu")

app = Flask(__name__)
model = None


def load_model():
    global model
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Не найден файл digit_gru.pt. Сначала запусти train.py!")

    data = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model = DigitNet().to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()
    print("Модель загружена.")


def prepare_image(image):
    gray = image.convert("L")
    arr = np.asarray(gray)
    ys, xs = np.where(arr < 210)
    if len(xs) == 0:
        raise ValueError("Сначала нарисуй число на холсте.")

    pad = max(8, int((ys.max() - ys.min() + 1) * 0.15))
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(gray.width, int(xs.max()) + pad + 1)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(gray.height, int(ys.max()) + pad + 1)

    crop = gray.crop((x0, y0, x1, y1))
    new_w = max(8, int(crop.width * HEIGHT / crop.height))
    crop = crop.resize((new_w, HEIGHT), Image.Resampling.LANCZOS)
    crop = Image.eval(crop, lambda p: 255 - p)

    padded_w = ((new_w + 15 + 3) // 4) * 4
    canvas = Image.new("L", (padded_w, HEIGHT), 0)
    canvas.paste(crop, (7, 0))

    tensor = torch.from_numpy(np.asarray(canvas, dtype=np.float32).copy() / 255.0)
    return tensor.unsqueeze(0).unsqueeze(0)


def decode_ctc(logits):
    probs = torch.softmax(logits, dim=-1).squeeze(0)
    best_probs, best_ids = probs.max(dim=-1)

    res = []
    conf_list = []
    prev = None
    for token, p in zip(best_ids.tolist(), best_probs.tolist()):
        if token != prev and token != BLANK:
            res.append(str(token))
            conf_list.append(p)
        prev = token

    conf = round(sum(conf_list) / len(conf_list) * 100, 1) if conf_list else 0.0
    return "".join(res), conf


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/status")
def status():
    count = 0
    if FEEDBACK_INDEX.exists():
        with FEEDBACK_INDEX.open("r", encoding="utf-8") as f:
            count = sum(1 for line in f if line.strip())
    return jsonify({"ready": model is not None, "feedback_count": count})


@app.post("/predict")
def predict():
    if model is None:
        return jsonify({"error": "Модель не загружена"}), 503

    try:
        file = request.files.get("image")
        if file is None:
            return jsonify({"error": "Картинка не пришла"}), 400

        img = Image.open(io.BytesIO(file.read())).convert("RGB")
        x = prepare_image(img).to(device)
        with torch.no_grad():
            logits = model(x)
            text, conf = decode_ctc(logits)

        if not text:
            return jsonify({"error": "Не получилось распознать, попробуй написать чётче"}), 422
        return jsonify({"text": text, "confidence": conf})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.post("/feedback")
def feedback():
    try:
        text = request.form.get("text", "").strip()
        if not re.fullmatch(r"[0-9]{1,12}", text):
            return jsonify({"error": "Введи от 1 до 12 цифр без пробелов"}), 400

        file = request.files.get("image")
        if file is None:
            return jsonify({"error": "Картинка не пришла"}), 400

        img = Image.open(io.BytesIO(file.read())).convert("RGB")
        prepare_image(img)

        FEEDBACK_IMAGES.mkdir(parents=True, exist_ok=True)
        name = f"{uuid.uuid4().hex}.png"
        img.save(FEEDBACK_IMAGES / name, format="PNG")

        with FEEDBACK_INDEX.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"file": f"images/{name}", "text": text}, ensure_ascii=False) + "\n")

        return jsonify({"saved": True, "text": text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    load_model()
    print("Сервер запущен: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
