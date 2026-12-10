import json
import os
import uuid
from io import BytesIO
from pathlib import Path

import pandas as pd
from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_file, session, url_for
from werkzeug.utils import secure_filename

from database.history import (
    add_record,
    get_dashboard_metrics,
    get_record_by_id,
    get_records,
    init_db,
    update_record_sources,
)
from services.chatbot_service import answer_farmer
from services.pdf_service import generate_diagnosis_pdf
from services.prediction_service import PredictionService
from services.rag_service import format_citations, retrieve
from services.recommendation_service import (
    SEVERITY_DISCLAIMER,
    build_recommendation,
    estimate_severity,
    parse_crop_and_disease,
)
from services.translation_service import LANGUAGES, translate_fields

BASE_DIR = Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

UPLOAD_DIR = BASE_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
LOW_CONFIDENCE_THRESHOLD = 45.0

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-secret-before-deployment")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# Resolve data paths relative to this file so the app works from any working directory.
disease_info = pd.read_csv(BASE_DIR / "disease_info.csv", encoding="cp1252").fillna("")
supplement_info = pd.read_csv(BASE_DIR / "supplement_info.csv", encoding="cp1252").fillna("")
_prediction_service = None
init_db()


def get_prediction_service():
    global _prediction_service
    if _prediction_service is None:
        _prediction_service = PredictionService()
    return _prediction_service


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def row_to_dict(frame, index):
    return frame.iloc[index].to_dict()


def _lookup_rows_for_record(record):
    class_index = record["class_index"]
    if class_index is not None and 0 <= int(class_index) < len(disease_info):
        idx = int(class_index)
        return idx, row_to_dict(disease_info, idx), row_to_dict(supplement_info, idx)

    matches = disease_info.index[disease_info["disease_name"] == record["disease_name"]].tolist()
    if matches:
        idx = int(matches[0])
        return idx, row_to_dict(disease_info, idx), row_to_dict(supplement_info, idx)
    return -1, {"disease_name": record["disease_name"], "description": "", "Possible Steps": ""}, {}


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.errorhandler(404)
def not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Endpoint not found."}), 404
    return render_template("index.html", languages=LANGUAGES, error="The requested page or report was not found."), 404


@app.errorhandler(500)
def internal_error(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal server error."}), 500
    return render_template("index.html", languages=LANGUAGES, error="An unexpected error occurred. Please try again."), 500


@app.errorhandler(413)
def too_large(_error):
    return render_template("index.html", languages=LANGUAGES, error="Image is too large. Please upload an image smaller than 8 MB."), 413


@app.route("/")
def home_page():
    return render_template("home.html")


@app.route("/contact")
def contact():
    return render_template("contact-us.html")


@app.route("/index", methods=["GET"])
def ai_engine_page():
    return render_template("index.html", languages=LANGUAGES)


@app.route("/mobile-device")
def mobile_device_detected_page():
    # Mobile devices are supported; retain the old URL but no longer block mobile users.
    return redirect(url_for("ai_engine_page"))


@app.route("/submit", methods=["POST"])
def submit():
    image = request.files.get("image")
    if not image or not image.filename:
        return render_template("index.html", languages=LANGUAGES, error="Please choose a leaf image first."), 400
    if not allowed_file(image.filename):
        return render_template("index.html", languages=LANGUAGES, error="Unsupported file type. Upload JPG, PNG or WEBP."), 400

    language = request.form.get("language", "en")
    if language not in LANGUAGES:
        language = "en"
    farmer_name = (request.form.get("farmer_name") or "Farmer").strip()[:80] or "Farmer"
    extension = Path(image.filename).suffix.lstrip(".").lower()
    if extension not in ALLOWED_EXTENSIONS:
        return render_template("index.html", languages=LANGUAGES, error="Unsupported file type. Upload JPG, PNG or WEBP."), 400
    stored_name = f"{uuid.uuid4().hex}.{extension}"
    image_path = UPLOAD_DIR / stored_name
    image.save(image_path)

    try:
        result = get_prediction_service().predict(image_path)
    except FileNotFoundError:
        image_path.unlink(missing_ok=True)
        app.logger.exception("Model file is missing")
        return render_template("index.html", languages=LANGUAGES, error="The pretrained model file is missing. Place plant_disease_model_1_latest.pt inside Flask Deployed App."), 503
    except ValueError as exc:
        image_path.unlink(missing_ok=True)
        return render_template("index.html", languages=LANGUAGES, error=str(exc)), 400
    except Exception:
        image_path.unlink(missing_ok=True)
        app.logger.exception("Prediction failed")
        return render_template("index.html", languages=LANGUAGES, error="We could not analyse this image. Please try a clearer leaf photo."), 500

    pred = result["class_index"]
    confidence = result["confidence"]
    low_confidence = confidence < LOW_CONFIDENCE_THRESHOLD
    disease_row = row_to_dict(disease_info, pred)
    supplement_row = row_to_dict(supplement_info, pred)
    raw_disease_name = str(disease_row.get("disease_name", "Unknown"))
    recommendation = build_recommendation(
        disease_row,
        supplement_row,
        pred,
        confidence=confidence,
        low_confidence_threshold=LOW_CONFIDENCE_THRESHOLD,
    )

    if low_confidence:
        recorded_disease_name = "Uncertain (Low Confidence)"
        display_disease_name = "Low Confidence Prediction"
        display_description = (
            f"The AI is not sufficiently confident in this diagnosis ({confidence:.1f}%, below the "
            f"{LOW_CONFIDENCE_THRESHOLD:.0f}% threshold). No pesticide recommendation will be provided "
            "until a higher-confidence diagnosis is available."
        )
        display_prevention = (
            "General Plant Care Advice:\n"
            "• Improve airflow\n"
            "• Remove visibly damaged leaves\n"
            "• Avoid overwatering or overhead watering\n"
            "• Monitor symptoms and upload another clear leaf image for a better diagnosis"
        )
        initial_citations = []
    else:
        recorded_disease_name = raw_disease_name
        display_disease_name = raw_disease_name
        display_description = disease_row.get("description", "")
        display_prevention = disease_row.get("Possible Steps", "")
        initial_citations = []
        try:
            initial_contexts = retrieve(f"Crop disease: {raw_disease_name}. management recovery", top_k=3)
            initial_citations = format_citations(initial_contexts)
        except Exception as exc:
            print(f"[CHATBOT ERROR] Initial retrieval failed ({type(exc).__name__}): {exc}", flush=True)
            initial_citations = []

    # Translate farmer-facing diagnosis content. Keep product brand names and URLs intact.
    fields = {
        "disease_name": display_disease_name,
        "possible_disease": raw_disease_name,
        "description": display_description,
        "prevention": display_prevention,
        "product_name": recommendation["product_name"],
        "dosage": recommendation["dosage"],
        "mixing": recommendation["mixing"],
        "timing": recommendation["timing"],
        "precautions": recommendation["precautions"],
        "organic": recommendation["organic"],
        "expected_results": recommendation["expected_results"],
        "severity_level": recommendation["severity_level"],
        "severity_basis": recommendation["severity_basis"],
        "severity_disclaimer": recommendation["severity_disclaimer"],
        "recovery_guidance": recommendation["recovery_guidance"],
        "tier_label": recommendation["confidence_tier"]["label"],
        "tier_status": recommendation["confidence_tier"]["status"],
        "tier_message": recommendation["confidence_tier"]["message"],
    }
    translated, translation_fallback = translate_fields(fields, language)
    recommendation.update({
        "product_name_display": translated["product_name"],
        "dosage_display": translated["dosage"],
        "mixing_display": translated["mixing"],
        "timing_display": translated["timing"],
        "precautions_display": translated["precautions"],
        "organic_display": translated["organic"],
        "expected_results_display": translated["expected_results"],
        "severity_level_display": translated["severity_level"],
        "severity_basis_display": translated["severity_basis"],
        "severity_disclaimer_display": translated["severity_disclaimer"],
        "recovery_guidance_display": translated["recovery_guidance"],
        "tier_label_display": translated["tier_label"],
        "tier_status_display": translated["tier_status"],
        "tier_message_display": translated["tier_message"],
    })

    if low_confidence:
        flash("Disease could not be identified accurately. Please upload another clear leaf image.", "warning")

    record_id = add_record(
        farmer_name,
        stored_name,
        recorded_disease_name,
        confidence,
        recommendation["product_name"],
        language,
        class_index=pred,
        crop_name=recommendation["crop_name"],
        severity_level=recommendation["severity_level"],
        recovery_guidance=recommendation["recovery_guidance"],
        sources=initial_citations,
    )

    session["diagnosis"] = {
        "record_id": record_id,
        "disease": recorded_disease_name,
        "confidence": confidence,
        "recommendation": recommendation,
        "language": language,
    }

    return render_template(
        "submit.html",
        title=translated["disease_name"],
        possible_disease=translated["possible_disease"],
        desc=translated["description"],
        prevent=translated["prevention"],
        image_url="" if low_confidence else disease_row.get("image_url", ""),
        pred=pred,
        sname=recommendation["product_name_display"],
        simage=recommendation["product_image"],
        buy_link=recommendation["buy_link"],
        confidence=confidence,
        image_filename=stored_name,
        recommendation=recommendation,
        language=language,
        language_name=LANGUAGES[language]["name"],
        translation_fallback=translation_fallback,
        low_confidence=low_confidence,
        original_disease=recorded_disease_name,
        record_id=record_id,
        initial_citations=initial_citations,
    )


@app.route("/api/chat", methods=["POST"])
def chat_api():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Please enter or speak a question."}), 400
    diagnosis = session.get("diagnosis")
    if not diagnosis:
        return jsonify({"error": "Please analyse a leaf image before asking disease-specific questions."}), 400
    response = answer_farmer(
        question,
        diagnosis["disease"],
        diagnosis["confidence"],
        diagnosis["recommendation"],
        diagnosis.get("language", "en"),
    )
    if response.get("source_details") and diagnosis.get("record_id"):
        update_record_sources(diagnosis["record_id"], response["source_details"])
    return jsonify(response)


@app.route("/api/assistant", methods=["POST"])
def general_assistant_api():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    language = payload.get("language", "en")
    if language not in LANGUAGES:
        language = "en"
    if not question:
        return jsonify({"error": "Please enter or speak a question."}), 400
    from services.translation_service import translate_text
    english_question, _ = translate_text(question, "en") if language != "en" else (question, False)
    q = english_question.lower()
    if any(term in q for term in ["organic", "natural", "home remedy"]):
        answer = "Start with crop hygiene: remove badly affected plant debris, clean tools, improve spacing and airflow, and avoid overhead watering where appropriate. Use only biological products approved for your crop and location."
    elif any(term in q for term in ["spray", "pesticide", "chemical", "dose"]):
        answer = "First identify the crop and likely disease. Use only a product registered for that crop and problem, and follow its label for dose, protective equipment, re-entry interval and pre-harvest interval. Do not mix products unless the label permits it."
    elif any(term in q for term in ["photo", "image", "picture", "upload"]):
        answer = "Take a sharp, well-lit close-up of one affected leaf. Keep the leaf in focus, avoid shadows and glare, and include enough of the leaf to show the pattern. Upload JPG, PNG or WEBP up to 8 MB."
    else:
        answer = "I can help with plant photo quality, crop hygiene, non-chemical prevention and safe pesticide-use principles. For a disease-specific assessment, upload a clear leaf image first. Confirm treatment choices with your local agricultural extension officer."
    translated, fallback = translate_text(answer, language)
    return jsonify({"answer": translated, "translation_fallback": fallback})


@app.route("/history")
def history():
    records = get_records()
    return render_template("history.html", records=records)


@app.route("/dashboard")
def dashboard():
    metrics = get_dashboard_metrics(language_names=LANGUAGES)
    return render_template("dashboard.html", metrics=metrics, languages=LANGUAGES)


@app.route("/download-report/<int:record_id>")
def download_report(record_id):
    record = get_record_by_id(record_id)
    if record is None:
        abort(404)

    class_index, disease_row, supplement_row = _lookup_rows_for_record(record)
    confidence = float(record["confidence"])
    is_low_conf = confidence < LOW_CONFIDENCE_THRESHOLD or str(record["disease_name"]).startswith("Uncertain")
    if class_index >= 0:
        rec = build_recommendation(
            disease_row,
            supplement_row,
            class_index,
            confidence=confidence,
            low_confidence_threshold=LOW_CONFIDENCE_THRESHOLD,
        )
    else:
        crop, short_disease = parse_crop_and_disease(record["disease_name"])
        severity = estimate_severity(
            -1,
            confidence,
            disease_row,
            low_confidence_threshold=LOW_CONFIDENCE_THRESHOLD,
        )
        rec = {
            "crop_name": crop,
            "short_disease": short_disease,
            "product_name": record["pesticide_recommended"] or "See local registered options",
            "organic": "Use crop hygiene, sanitation, and locally approved biological options.",
            "severity_level": record["severity_level"] or severity["level"],
            "severity_basis": severity["basis"],
            "severity_disclaimer": SEVERITY_DISCLAIMER,
            "recovery_guidance": record["recovery_guidance"] or "Monitor new leaf growth and consult a local extension officer.",
        }

    stored_sources = []
    if record["sources_json"]:
        try:
            stored_sources = json.loads(record["sources_json"])
        except (TypeError, ValueError):
            stored_sources = []

    crop_name = record["crop_name"] or rec["crop_name"]
    _, short_disease = parse_crop_and_disease(record["disease_name"])
    lang_code = record["language"] or "en"
    lang_name = LANGUAGES.get(lang_code, {}).get("name", lang_code.upper())

    symptoms_text = (
        "Model confidence was below the reliability threshold; no specific disease symptoms were matched."
        if is_low_conf
        else disease_row.get("description", "")
    )
    causes_text = (
        "General plant care: water at the root zone, maintain spacing/airflow, sanitize tools, and retake a clear leaf photo."
        if is_low_conf
        else disease_row.get("Possible Steps", "")
    )
    pesticide_text = (
        "None recommended (low-confidence screening result). Confirm diagnosis before applying any agrochemical."
        if is_low_conf
        else (
            f"{record['pesticide_recommended'] or rec['product_name']}. "
            "Follow the locally registered product label for verified dosage, PHI, REI, and PPE."
        )
    )

    report_data = {
        "record_id": record["id"],
        "farmer_name": record["farmer_name"],
        "created_at": record["created_at"],
        "crop": crop_name,
        "disease": short_disease,
        "confidence": confidence,
        "severity_level": record["severity_level"] or rec["severity_level"],
        "severity_basis": rec["severity_basis"],
        "severity_disclaimer": rec["severity_disclaimer"],
        "symptoms": symptoms_text,
        "causes": causes_text,
        "pesticides": pesticide_text,
        "organic_alternatives": rec["organic"],
        "recovery_guidance": record["recovery_guidance"] or rec["recovery_guidance"],
        "sources": stored_sources,
        "language_name": lang_name,
    }

    pdf_bytes = generate_diagnosis_pdf(report_data)
    return send_file(
        BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"plant_health_report_{record_id}.pdf",
    )


@app.route("/market", methods=["GET", "POST"])
def market():
    return render_template(
        "market.html",
        supplement_image=list(supplement_info["supplement image"]),
        supplement_name=list(supplement_info["supplement name"]),
        disease=list(supplement_info["disease_name"]),
        buy=list(supplement_info["buy link"]),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
