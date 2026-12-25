from pathlib import Path
import uuid
import cv2
import numpy as np
from flask import Flask, render_template, request, url_for

from src.inference import load_model, predict_array

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "models" / "unet.pth"
RESULTS_DIR = BASE_DIR / "static" / "results"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        uploaded = request.files.get("image")
        try:
            threshold = float(request.form.get("threshold", "0.8"))
            if not 0.0 < threshold < 1.0:
                raise ValueError("Threshold must be between 0 and 1.")
            if uploaded is None or not uploaded.filename:
                raise ValueError("Please choose a CT image.")
            if not allowed_file(uploaded.filename):
                raise ValueError("Unsupported image format.")
            if not WEIGHTS_PATH.exists():
                raise FileNotFoundError(
                    "Model weights are missing. Train the model first or add "
                    "models/unet.pth, then restart the application."
                )

            file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError("The uploaded file is not a readable image.")

            model, device = load_model(WEIGHTS_PATH)
            image_norm, probability, mask, overlay = predict_array(
                image, model, device, threshold=threshold
            )

            token = uuid.uuid4().hex
            input_name = f"{token}_input.png"
            mask_name = f"{token}_mask.png"
            overlay_name = f"{token}_overlay.png"

            cv2.imwrite(str(RESULTS_DIR / input_name),
                        (image_norm * 255).clip(0, 255).astype(np.uint8))
            cv2.imwrite(str(RESULTS_DIR / mask_name), mask * 255)
            cv2.imwrite(str(RESULTS_DIR / overlay_name),
                        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

            lesion_pixels = int(mask.sum())
            total_pixels = int(mask.size)
            result = {
                "input": url_for("static", filename=f"results/{input_name}"),
                "mask": url_for("static", filename=f"results/{mask_name}"),
                "overlay": url_for("static", filename=f"results/{overlay_name}"),
                "lesion_pixels": lesion_pixels,
                "total_pixels": total_pixels,
                "area_percent": round(100.0 * lesion_pixels / total_pixels, 2),
            }
        except Exception as exc:
            error = str(exc)

    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
