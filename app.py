import json
from pathlib import Path

from flask import Flask, jsonify, render_template, send_file

app = Flask(__name__)

ROOT = Path(__file__).resolve().parent
RECOGNITION_MODEL_PATH = ROOT / "models" / "sign_model.json"
HAND_LANDMARKER_MODEL_PATH = ROOT / "models" / "hand_landmarker.task"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/recognition_model")
def recognition_model():
    if not RECOGNITION_MODEL_PATH.is_file():
        return jsonify({
            "ready": False,
            "message": "Няма обучен модел. Съберете примери и обучете модела.",
        })
    return jsonify({"ready": True, "model": json.loads(RECOGNITION_MODEL_PATH.read_text(encoding="utf-8"))})


@app.route("/hand_landmarker.task")
def hand_landmarker_model():
    if not HAND_LANDMARKER_MODEL_PATH.is_file():
        return jsonify({"error": "Run `python download_hand_model.py` first."}), 404
    return send_file(HAND_LANDMARKER_MODEL_PATH, mimetype="application/octet-stream")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
