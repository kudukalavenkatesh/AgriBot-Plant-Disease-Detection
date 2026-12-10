HEALTHY_CLASSES = {3, 5, 7, 11, 15, 18, 20, 23, 24, 25, 28, 38}
BACKGROUND_CLASS = 4
HIGH_SPREAD_DISEASES = {1, 2, 10, 12, 13, 16, 21, 22, 29, 30, 31, 36, 37}
DEFAULT_LOW_CONFIDENCE_THRESHOLD = 45.0
HIGH_CONFIDENCE_THRESHOLD = 75.0

SEVERITY_DISCLAIMER = (
    "This is an estimated severity indicator and not a validated agricultural severity assessment."
)


def parse_crop_and_disease(disease_name: str) -> tuple[str, str]:
    """Split a CSV disease label such as 'Tomato : Early Blight' into (crop, disease)."""
    text = str(disease_name or "").strip()
    if " : " in text:
        crop, disease = text.split(" : ", 1)
        return crop.strip(), disease.strip()
    if "___" in text:
        crop, disease = text.split("___", 1)
        return crop.replace("_", " ").strip(), disease.replace("_", " ").strip()
    if text.lower().startswith("background"):
        return "No crop detected", text
    if text.lower().startswith("uncertain"):
        return "Uncertain crop", text
    return "Plant", text or "Unknown"


def get_confidence_tier(
    confidence: float,
    low_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
    high_threshold: float = HIGH_CONFIDENCE_THRESHOLD,
) -> dict:
    """Classify confidence into Low (<45%), Medium (45-74%), or High (75-100%)."""
    conf = float(confidence or 0.0)
    if conf < low_threshold:
        return {
            "tier": "low",
            "label": "Low Confidence",
            "status": "Diagnosis Uncertain",
            "badge_class": "text-bg-danger",
            "alert_class": "alert-warning",
            "message": (
                "The AI is not sufficiently confident in this diagnosis. "
                "No pesticide recommendation will be provided until a higher-confidence diagnosis is available."
            ),
        }
    if conf < high_threshold:
        return {
            "tier": "medium",
            "label": "Medium Confidence",
            "status": "Provisional Diagnosis",
            "badge_class": "text-bg-warning",
            "alert_class": "alert-warning",
            "message": (
                "Provisional diagnosis. Review recommendations carefully and confirm with a "
                "local agricultural extension officer before taking treatment action."
            ),
        }
    return {
        "tier": "high",
        "label": "High Confidence",
        "status": "Diagnosis Likely Reliable",
        "badge_class": "text-bg-success",
        "alert_class": "alert-success",
        "message": "Diagnosis likely reliable. Always verify chemical use against registered product labels.",
    }


def estimate_severity(
    class_index: int,
    confidence: float,
    disease_row: dict,
    low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
) -> dict:
    """Produce a transparent Low/Moderate/High/Unknown severity estimate with explicit disclaimer."""
    if confidence is not None and confidence < low_confidence_threshold:
        return {
            "level": "Unknown",
            "basis": "Diagnosis confidence is too low to estimate severity reliably.",
            "disclaimer": SEVERITY_DISCLAIMER,
        }
    if class_index == BACKGROUND_CLASS:
        return {
            "level": "Not applicable",
            "basis": "No plant leaf was detected in the image.",
            "disclaimer": SEVERITY_DISCLAIMER,
        }
    if class_index in HEALTHY_CLASSES:
        return {
            "level": "Low (Healthy)",
            "basis": f"Classified as healthy ({confidence:.1f}% model confidence); continue routine field monitoring.",
            "disclaimer": SEVERITY_DISCLAIMER,
        }

    description = str(disease_row.get("description", "") or "").lower()
    severe_cues = any(
        term in description
        for term in ("defoliation", "complete crop loss", "die", "rot", "wilt", "canker", "blight")
    )
    high_spread = class_index in HIGH_SPREAD_DISEASES

    if (confidence >= 80.0 and (high_spread or severe_cues)) or confidence >= 92.0:
        level = "High"
    elif confidence >= 55.0 or high_spread or severe_cues:
        level = "Moderate"
    else:
        level = "Low"

    risk_note = "high-spread/aggressive pathogen profile" if (high_spread or severe_cues) else "standard foliar progression profile"
    return {
        "level": level,
        "basis": (
            f"Estimated from model confidence ({confidence:.1f}%) and available disease information "
            f"({risk_note})."
        ),
        "disclaimer": SEVERITY_DISCLAIMER,
    }


def build_recovery_guidance(
    disease_row: dict,
    class_index: int,
    severity: dict,
    is_low_confidence: bool = False,
) -> str:
    """Build evidence-based recovery guidance, or general plant-care advice when uncertain."""
    if is_low_confidence:
        return (
            "General Plant Care Advice: Improve airflow, remove visibly damaged leaves, "
            "avoid overwatering or overhead watering, and upload another clear leaf image for a better diagnosis."
        )
    if class_index == BACKGROUND_CLASS:
        return (
            "Retake a sharp close-up photo of a single symptomatic leaf in natural daylight so the "
            "screening model can evaluate the crop."
        )
    if class_index in HEALTHY_CLASSES:
        return (
            "Maintain balanced irrigation, inspect the undersides of new leaves weekly, and keep field "
            "sanitation high to prevent opportunistic infections."
        )

    possible_steps = str(disease_row.get("Possible Steps", "") or "").strip()
    first_step = ""
    if possible_steps:
        lines = [line.strip() for line in possible_steps.splitlines() if line.strip()]
        first_step = " ".join(lines[:2])

    level = severity.get("level", "Moderate")
    if level == "High":
        action_note = (
            "Isolate or prune heavily infected leaves promptly, sanitize pruning tools between plants, "
            "avoid overhead irrigation, and consult a local KVK or agricultural extension officer before applying registered treatments."
        )
    elif level == "Moderate":
        action_note = (
            "Remove severely affected lower leaves, improve canopy airflow and spacing, water at the root zone "
            "early in the day, and monitor new flush every 3–5 days."
        )
    else:
        action_note = (
            "Confirm symptoms with a second clear leaf photo, maintain good crop hygiene, and monitor surrounding "
            "plants over the next 7 days before deciding on chemical intervention."
        )

    base = f"{action_note} Existing damaged leaves may not recover; track recovery on newly emerging foliage."
    if first_step:
        return f"{base} Field care reference: {first_step}"
    return base


def build_recommendation(
    disease_row,
    supplement_row,
    class_index,
    confidence=None,
    low_confidence_threshold=DEFAULT_LOW_CONFIDENCE_THRESHOLD,
):
    is_low_confidence = confidence is not None and float(confidence) < float(low_confidence_threshold)
    healthy = (not is_low_confidence) and (class_index in HEALTHY_CLASSES)
    background = (not is_low_confidence) and (class_index == BACKGROUND_CLASS)
    conf_value = float(confidence) if confidence is not None else 85.0
    confidence_tier = get_confidence_tier(conf_value, low_threshold=low_confidence_threshold)

    severity = estimate_severity(
        class_index,
        conf_value,
        disease_row,
        low_confidence_threshold=low_confidence_threshold,
    )
    recovery_guidance = build_recovery_guidance(
        disease_row,
        class_index,
        severity,
        is_low_confidence=is_low_confidence,
    )

    if is_low_confidence:
        return {
            "is_low_confidence": True,
            "disable_recommendations": True,
            "disable_severity": True,
            "show_reupload_warning": True,
            "confidence_tier": confidence_tier,
            "is_healthy": False,
            "is_background": False,
            "crop_name": "Uncertain crop",
            "short_disease": "Diagnosis Uncertain",
            "product_name": "None (confidence below safe threshold)",
            "active_ingredient": "",
            "dosage": "",
            "mixing": "",
            "timing": "",
            "precautions": "",
            "organic": (
                "Avoid overhead watering, maintain good airflow, remove visibly damaged leaves, "
                "and monitor symptoms."
            ),
            "expected_results": "",
            "severity_level": severity["level"],
            "severity_basis": severity["basis"],
            "severity_disclaimer": severity["disclaimer"],
            "recovery_guidance": recovery_guidance,
            "buy_link": "",
            "product_image": "",
            "source_steps": "",
        }

    product_name = str(supplement_row.get("supplement name", "")).strip()
    crop_name, short_disease = parse_crop_and_disease(disease_row.get("disease_name", ""))

    return {
        "is_low_confidence": False,
        "disable_recommendations": False,
        "disable_severity": False,
        "show_reupload_warning": False,
        "confidence_tier": confidence_tier,
        "is_healthy": healthy,
        "is_background": background,
        "crop_name": crop_name,
        "short_disease": short_disease,
        "product_name": product_name if not healthy and not background else "Not recommended for this prediction",
        "active_ingredient": "Check the product label for the active ingredient and formulation.",
        "dosage": "The source dataset does not provide a verified dosage. Use only the dosage on the locally registered product label or ask your agricultural extension officer.",
        "mixing": "Follow the label's water-volume and mixing sequence exactly. Do not mix products unless the label permits it.",
        "timing": "Apply only when the product label permits and weather conditions are suitable; avoid windy conditions and rain immediately after application.",
        "precautions": "Wear label-recommended protective equipment, keep people and animals away during application, observe the re-entry and pre-harvest intervals, and never exceed label rates.",
        "organic": "Consider sanitation, removal of severely affected plant parts, clean tools, suitable crop rotation, and locally approved biological products. Confirm suitability for the crop and disease before use.",
        "expected_results": "Results depend on crop, disease stage, weather, and correct diagnosis. Monitor new growth; existing damaged leaves may not recover.",
        "severity_level": severity["level"],
        "severity_basis": severity["basis"],
        "severity_disclaimer": severity["disclaimer"],
        "recovery_guidance": recovery_guidance,
        "buy_link": str(supplement_row.get("buy link", "")),
        "product_image": str(supplement_row.get("supplement image", "")),
        "source_steps": str(disease_row.get("Possible Steps", "")),
    }
