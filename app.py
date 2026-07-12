"""
Flask application for AI-powered Malaria Detection from Blood Smear Images.

Routes:
    GET  /                     Home page
    GET  /about                About Malaria (informational page)
    GET  /upload                Upload page (drag & drop UI)
    POST /api/predict           Prediction + Grad-CAM API (multipart/form-data, returns JSON)
    GET  /result/<result_id>    Renders the prediction result page
    GET  /download/<result_id>  Downloads a PDF report for a past prediction
    GET  /model-info            Model architecture / performance info page
    GET  /history                Recent prediction history (session-based)
"""

import os
import uuid
import logging
from datetime import datetime

from flask import (
    Flask, render_template, request, jsonify, send_from_directory,
    abort, session, url_for
)

import config
from utils.logger import setup_logging
from utils.validators import validate_upload, ValidationError
from utils.report import generate_pdf_report
from inference.predict import predict_image, get_model

logger = setup_logging(__name__)

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = config.UPLOAD_FOLDER

# In-memory store of recent prediction results, keyed by result_id.
# Adequate for a single-process demo/deployment; swap for a database
# or persistent cache in a multi-worker production deployment.
_RESULTS_STORE = {}
_MAX_HISTORY = 50


@app.errorhandler(413)
def handle_file_too_large(e):
    max_mb = config.MAX_CONTENT_LENGTH / (1024 * 1024)
    message = f"File too large. Maximum allowed size is {max_mb:.0f} MB."
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": message}), 413
    return render_template("error.html", message=message), 413


@app.errorhandler(404)
def handle_not_found(e):
    return render_template("error.html", message="Page not found."), 404


@app.errorhandler(500)
def handle_server_error(e):
    logger.exception("Unhandled server error")
    return render_template("error.html", message="An internal error occurred."), 500


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/upload")
def upload_page():
    return render_template("upload.html")


@app.route("/model-info")
def model_info():
    history = {}
    metrics = {}
    if os.path.isfile(config.HISTORY_PATH):
        import json
        with open(config.HISTORY_PATH) as f:
            history = json.load(f)
    metrics_path = os.path.join(config.PLOTS_FOLDER, "test_metrics.json")
    if os.path.isfile(metrics_path):
        import json
        with open(metrics_path) as f:
            metrics = json.load(f)
    return render_template("model_info.html", history=history, metrics=metrics)


@app.route("/history")
def history_page():
    result_ids = session.get("history", [])
    results = [_RESULTS_STORE[r] for r in result_ids if r in _RESULTS_STORE]
    return render_template("history.html", results=results)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Handles the AJAX upload + prediction + Grad-CAM generation request."""
    try:
        file_storage = request.files.get("image")
        filename = validate_upload(file_storage)
    except ValidationError as exc:
        logger.warning("Upload validation failed: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 400

    result_id = uuid.uuid4().hex
    ext = filename.rsplit(".", 1)[1].lower()
    stored_filename = f"{result_id}.{ext}"
    upload_path = os.path.join(config.UPLOAD_FOLDER, stored_filename)

    try:
        file_storage.save(upload_path)
        result = predict_image(upload_path, save_id=result_id)
    except Exception as exc:
        logger.exception("Prediction pipeline failed")
        return jsonify({"success": False, "error": "Prediction failed. Please try a different image."}), 500

    result["result_id"] = result_id
    result["original_url"] = f"uploads/{stored_filename}"
    result["original_filename"] = filename

    _RESULTS_STORE[result_id] = result
    if len(_RESULTS_STORE) > _MAX_HISTORY:
        oldest_key = next(iter(_RESULTS_STORE))
        _RESULTS_STORE.pop(oldest_key, None)

    history = session.get("history", [])
    history.insert(0, result_id)
    session["history"] = history[:_MAX_HISTORY]

    result["success"] = True
    result["result_url"] = url_for("result_page", result_id=result_id)
    return jsonify(result)


@app.route("/result/<result_id>")
def result_page(result_id):
    result = _RESULTS_STORE.get(result_id)
    if result is None:
        abort(404)
    return render_template("result.html", result=result, disclaimer=config.DISCLAIMER)


@app.route("/download/<result_id>")
def download_report(result_id):
    result = _RESULTS_STORE.get(result_id)
    if result is None:
        abort(404)

    report_filename = f"{result_id}_report.pdf"
    report_path = os.path.join(config.REPORTS_FOLDER, report_filename)

    original_path = os.path.join(config.STATIC_DIR, result["original_url"])
    overlay_path = os.path.join(config.STATIC_DIR, result["overlay_url"])

    if not os.path.isfile(report_path):
        generate_pdf_report(
            report_path=report_path,
            original_image_path=original_path,
            overlay_image_path=overlay_path,
            prediction=result["prediction"],
            confidence=result["confidence"],
            status=result["status"],
            risk_level=result["risk_level"],
            prediction_time=datetime.fromisoformat(result["prediction_time"]),
        )

    return send_from_directory(config.REPORTS_FOLDER, report_filename, as_attachment=True,
                                download_name=f"malaria_report_{result_id[:8]}.pdf")


if __name__ == "__main__":
    logger.info("Starting Malaria Detection Flask app...")
    # Load the model once at startup so the first request isn't slow.
    get_model()
    app.run(host="0.0.0.0", port=5000, debug=True)
