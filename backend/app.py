import os, time, uuid
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from utils.infer import load_model, predict_image

# backend folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# project root (ActionSense/)
PROJECT_ROOT = os.path.dirname(BASE_DIR)

MODEL_DIR  = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUT_DIR    = os.path.join(BASE_DIR, "outputs")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

ALLOWED_IMG = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = Flask(
    __name__,
    template_folder=os.path.join(PROJECT_ROOT, "templates"),  # ✅ root/templates
    static_folder=os.path.join(PROJECT_ROOT, "static"),        # ✅ root/static
    static_url_path="/static",
)
CORS(app)

# load model once at startup
MODEL_OK = True
MODEL_ERROR = ""
try:
    rec_model, rec_tf, idx_to_class, device, img_size = load_model(MODEL_DIR)
except Exception as e:
    MODEL_OK = False
    MODEL_ERROR = str(e)
    rec_model = rec_tf = idx_to_class = device = img_size = None

@app.get("/")
def home():
    return render_template("home.html")

@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": MODEL_OK,
        "model_error": MODEL_ERROR,
        "model_dir": MODEL_DIR,
        "templates_dir": os.path.join(PROJECT_ROOT, "templates"),
        "static_dir": os.path.join(PROJECT_ROOT, "static"),
        "uploads_dir": UPLOAD_DIR,
        "time": time.strftime("%Y-%m-%d %H:%M:%S")
    })

def _ext_ok(filename: str):
    ext = os.path.splitext(filename.lower())[1]
    return ext in ALLOWED_IMG

@app.post("/api/predict")
def predict():
    if not MODEL_OK:
        return jsonify({"ok": False, "error": f"Model not loaded: {MODEL_ERROR}"}), 500

    if "file" not in request.files:
        return jsonify({"ok": False, "error": "Send image as form-data key='file'"}), 400

    f = request.files["file"]
    if not f or not f.filename:
        return jsonify({"ok": False, "error": "Empty file"}), 400

    name = secure_filename(f.filename)
    if not _ext_ok(name):
        return jsonify({"ok": False, "error": "Only image files allowed (jpg/png/webp)"}), 400

    uid = uuid.uuid4().hex[:10]
    save_name = f"{uid}_{name}"
    save_path = os.path.join(UPLOAD_DIR, save_name)
    f.save(save_path)

    pred = predict_image(rec_model, rec_tf, idx_to_class, device, save_path)
    pred["ok"] = True
    pred["input_file"] = save_name
    return jsonify(pred)

@app.get("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
