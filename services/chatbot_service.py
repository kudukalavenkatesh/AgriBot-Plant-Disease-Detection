"""OpenAI farmer assistant with FAISS retrieval, page-level citations, and safe fallback."""
import os
import traceback

from services.rag_service import format_citations, retrieve
from services.translation_service import translate_text

DISCLAIMER = (
    "A photo-based prediction is a screening aid, not a laboratory diagnosis. "
    "For crop-specific chemical use, follow the locally registered product label "
    "and consult your agricultural extension officer."
)

UNAVAILABLE_NOTICE = "AI assistant unavailable. Showing local recommendation data."

SYSTEM_PROMPT = """You are a cautious agricultural information assistant for farmers in India.
Use the supplied retrieved reference excerpts as the evidence base. Cite factual
claims inline as [Source: filename, Page X] when page numbers are present (or [Source: filename]).
If the excerpts do not support a requested pesticide active ingredient, dose, dilution,
tank mix, spray interval, maximum applications, pre-harvest interval (PHI), or re-entry
interval (REI), explicitly say that the exact label information is not available and do not guess.
Do not claim that an image prediction is a confirmed diagnosis. Distinguish symptoms, possible
causes, and actions. Prefer integrated pest management, sanitation, monitoring, and locally
approved biological options where relevant. Never promise recovery or a guaranteed result.
Mention PPE, children, animals, water bodies, pollinators, wind and rain precautions when
chemical use is discussed. Give a clear, practical answer in the requested language. If the
evidence is weak or model confidence is below threshold, say so and recommend local extension/agronomy confirmation."""


def _fallback_answer(question, disease, confidence, recommendation):
    q = question.lower()
    is_low_conf = bool(recommendation.get("is_low_confidence")) or float(confidence or 0.0) < 45.0
    product = recommendation.get("product_name") or "See locally registered options"
    recovery = recommendation.get("recovery_guidance") or ""
    organic = recommendation.get("organic") or (
        "Use crop hygiene, remove severely affected debris, clean tools, improve airflow "
        "and consider only locally approved biological controls."
    )

    if is_low_conf:
        detail = (
            f"The image model confidence was only {float(confidence):.1f}%, which is too low to establish a "
            f"disease diagnosis. Do not apply disease-specific pesticides based on this result. {organic} "
            "Please upload a sharper, well-lit close-up of a single affected leaf or consult a local agricultural extension officer."
        )
    elif any(k in q for k in ["spray", "frequency", "often", "how many", "dose", "dosage", "mix"]):
        detail = (
            f"Local reference product: {product}. "
            "I don't have a verified product-label dose or spray interval for this result. "
            "Do not estimate a dose or mix products. Check the exact locally registered "
            "product label for crop, disease, formulation, rate, PHI and REI; use label PPE."
        )
    elif any(k in q for k in ["organic", "natural", "home remedy"]):
        detail = f"{organic} Avoid unverified homemade mixtures."
    elif any(k in q for k in ["recover", "recovery", "cure", "heal", "severity"]):
        detail = (
            f"Estimated severity: {recommendation.get('severity_level', 'Not assessed')}. "
            f"{recovery or organic}"
        )
    elif any(k in q for k in ["cost", "price"]):
        detail = "I do not have a verified live local price feed. Prices depend on formulation, pack size and seller."
    else:
        steps = (recommendation.get("source_steps") or "").strip()
        steps_snippet = f" Local guidance: {steps[:280]}" if steps else ""
        detail = (
            f"The image model predicted {disease} with {confidence:.1f}% model confidence "
            f"(suggested reference product: {product}).{steps_snippet} "
            f"Organic options: {organic}"
        )
    return f"{UNAVAILABLE_NOTICE} {detail} {DISCLAIMER}".strip()


def answer_farmer(
    question,
    disease,
    confidence,
    recommendation,
    language="en",
    client=None,
    contexts_override=None,
):
    question_en, _ = translate_text(question, "en") if language != "en" else (question, False)
    is_low_conf = bool(recommendation.get("is_low_confidence")) or float(confidence or 0.0) < 45.0
    retrieval_query = (
        f"General crop hygiene leaf photo quality integrated pest management. Farmer question: {question_en}"
        if is_low_conf
        else f"Crop disease: {disease}. Farmer question: {question_en}"
    )

    if contexts_override is not None:
        contexts = contexts_override
    else:
        try:
            contexts = retrieve(retrieval_query, top_k=5, client=client)
        except Exception as exc:
            print(f"[CHATBOT ERROR] Retrieval failed ({type(exc).__name__}): {exc}", flush=True)
            traceback.print_exc()
            contexts = []

    citations = format_citations(contexts)
    source_labels = [c["label"] for c in citations]

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key and client is None:
        print("[CHATBOT ERROR] OPENAI_API_KEY is missing in environment.", flush=True)
        answer = _fallback_answer(question_en, disease, confidence, recommendation)
        translated, fallback = translate_text(answer, language)
        return {
            "answer": translated,
            "sources": [],
            "source_details": [],
            "translation_fallback": fallback,
            "mode": "safe_fallback",
            "notice": UNAVAILABLE_NOTICE,
        }

    try:
        if client is not None:
            active_client = client
        else:
            from openai import OpenAI
            active_client = OpenAI(api_key=api_key)

        context_lines = []
        for item in contexts:
            page_tag = f", Page {item['page']}" if item.get("page") is not None else ""
            context_lines.append(f"[Source: {item['source']}{page_tag}]\n{item['text']}")
        context_text = (
            "\n\n".join(context_lines)
            or "No reference excerpts were retrieved. Do not provide unsupported crop-specific chemical instructions."
        )
        requested_language = {
            "en": "English",
            "te": "Telugu",
            "hi": "Hindi",
            "ta": "Tamil",
            "kn": "Kannada",
            "ml": "Malayalam",
            "mr": "Marathi",
        }.get(language, "English")
        prediction_summary = (
            f"Uncertain / low-confidence screening ({confidence:.1f}%, below 45% threshold — do NOT treat as an established disease)"
            if is_low_conf
            else f"{disease} (Model confidence: {confidence:.1f}%)"
        )
        user_content = f"""Farmer question: {question_en}
Screening status: {prediction_summary}
Estimated severity indicator: {recommendation.get('severity_level', 'Unknown')}
Existing dataset recommendation (not verified label directions): {recommendation.get('product_name', '')}
General organic guidance in app: {recommendation.get('organic', '')}
Answer language: {requested_language}

Retrieved reference excerpts:
{context_text}

Answer the farmer directly. Cite sources with document name and page number when available. If confidence is low or no sources support a requested label-specific fact, state that clearly."""
        completion = active_client.chat.completions.create(
            model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        answer = (completion.choices[0].message.content or "").strip()
        if not answer:
            raise RuntimeError("The assistant returned an empty response.")
        return {
            "answer": answer,
            "sources": source_labels,
            "source_details": citations,
            "translation_fallback": False,
            "mode": "openai_rag" if contexts else "openai_no_retrieval",
        }
    except Exception as exc:
        print(f"[CHATBOT ERROR] {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        # Keep the app usable during API/network outages; never fabricate a success.
        answer = _fallback_answer(question_en, disease, confidence, recommendation)
        translated, fallback = translate_text(answer, language)
        return {
            "answer": translated,
            "sources": [],
            "source_details": [],
            "translation_fallback": fallback,
            "mode": "safe_fallback",
            "notice": UNAVAILABLE_NOTICE,
            "error_detail": f"{type(exc).__name__}: {exc}",
        }
