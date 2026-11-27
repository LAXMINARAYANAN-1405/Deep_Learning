"""
webapp/app.py

Flask web application for Oral Cancer Histopathology Classification.

Routes:
  GET  /          → upload form
  POST /predict   → run inference + Grad-CAM, return results page
  GET  /about     → project information page

Both model checkpoints are loaded at startup via webapp/inference.py.
No training or weight mutation occurs at any point.
"""

import os
import uuid
from pathlib import Path

from flask import Flask, request, render_template, redirect, url_for, jsonify
from werkzeug.utils import secure_filename

# inference module loads both checkpoints at import time
from inference import predict_and_gradcam, get_model_info

# ---------------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = Path(__file__).resolve().parent / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024   # 16 MB hard cap

app = Flask(__name__)
app.config["UPLOAD_FOLDER"]    = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.secret_key = "oral-cancer-gradcam-research-prototype"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def _save_upload(file_obj) -> Path:
    """Saves the uploaded file with a UUID prefix to avoid collisions."""
    original_name = secure_filename(file_obj.filename)
    unique_name   = f"{uuid.uuid4().hex}_{original_name}"
    dest = UPLOAD_FOLDER / unique_name
    file_obj.save(str(dest))
    return dest


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    model_info = get_model_info()
    return render_template("index.html", model_info=model_info)


@app.route("/predict", methods=["POST"])
def predict():
    # --- Validate file ---
    if "image" not in request.files:
        return render_template(
            "index.html",
            model_info=get_model_info(),
            error="No file part in the request. Please choose an image file."
        )

    file = request.files["image"]
    if file.filename == "":
        return render_template(
            "index.html",
            model_info=get_model_info(),
            error="No file selected. Please choose a JPG or PNG image."
        )

    if not _allowed_file(file.filename):
        return render_template(
            "index.html",
            model_info=get_model_info(),
            error=f"Unsupported file type '{file.filename.rsplit('.', 1)[-1]}'. "
                  "Please upload a JPG, JPEG, or PNG image."
        )

    # --- Validate model selection ---
    arch = request.form.get("model", "efficientnetb0").strip().lower()
    if arch not in ("efficientnetb0", "resnet50"):
        return render_template(
            "index.html",
            model_info=get_model_info(),
            error=f"Unknown model '{arch}'. Please select EfficientNetB0 or ResNet50."
        )

    # --- Save & process ---
    saved_path = _save_upload(file)
    try:
        from PIL import Image
        pil_img = Image.open(str(saved_path))
        result  = predict_and_gradcam(pil_img, arch)
    except Exception as exc:
        return render_template(
            "index.html",
            model_info=get_model_info(),
            error=f"Processing error: {exc}"
        )
    finally:
        # Remove the saved file after processing; images are served as base64
        try:
            saved_path.unlink(missing_ok=True)
        except Exception:
            pass

    if result.get("error"):
        return render_template(
            "index.html",
            model_info=get_model_info(),
            error=f"Inference error: {result['error']}"
        )

    return render_template(
        "result.html",
        result=result,
        model_info=get_model_info(),
        original_filename=secure_filename(file.filename),
    )


@app.route("/about")
def about():
    return render_template("about.html", model_info=get_model_info())


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def request_entity_too_large(e):
    return render_template(
        "index.html",
        model_info=get_model_info(),
        error="Uploaded file is too large (maximum 16 MB). Please use a smaller image."
    ), 413


@app.errorhandler(500)
def internal_error(e):
    return render_template(
        "index.html",
        model_info=get_model_info(),
        error="An internal server error occurred. Please try again."
    ), 500


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  Oral Cancer Histopathology Classification — Research Prototype")
    print("  http://127.0.0.1:5000")
    print("=" * 70 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
