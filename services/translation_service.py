from functools import lru_cache

LANGUAGES = {
    "en": {"name": "English", "speech": "en-IN"},
    "te": {"name": "Telugu", "speech": "te-IN"},
    "hi": {"name": "Hindi", "speech": "hi-IN"},
    "ta": {"name": "Tamil", "speech": "ta-IN"},
    "kn": {"name": "Kannada", "speech": "kn-IN"},
    "ml": {"name": "Malayalam", "speech": "ml-IN"},
    "mr": {"name": "Marathi", "speech": "mr-IN"},
}


@lru_cache(maxsize=1024)
def _translate_cached(text: str, target_language: str) -> str:
    """Translate text and raise on failure so failed attempts are never cached."""
    from deep_translator import GoogleTranslator
    translated = GoogleTranslator(source="auto", target=target_language).translate(text)
    if not translated:
        raise RuntimeError("Empty translation returned")
    return translated


def translate_text(text, target_language):
    text = str(text or "")
    if not text or target_language == "en":
        return text, False
    if target_language not in LANGUAGES:
        return text, True
    try:
        return _translate_cached(text, target_language), False
    except Exception:
        # Never block diagnosis or cache transient translation failures.
        return text, True


def translate_fields(fields, language):
    translated, fallback = {}, False
    for key, value in fields.items():
        translated[key], used_fallback = translate_text(str(value or ""), language)
        fallback = fallback or used_fallback
    return translated, fallback
