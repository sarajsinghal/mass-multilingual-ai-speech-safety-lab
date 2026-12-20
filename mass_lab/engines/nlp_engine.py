"""Multilingual Hindi-English NLP, Code-Switching, NER, Classification & Similarity."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROMAN_HINDI_LEXICON = {
    "mera", "meri", "mere", "tera", "teri", "aap", "aapka", "aapki", "hum", "humara",
    "tum", "tumhara", "mujhe", "mereko", "mujhko", "kya", "kab", "kaise", "kyu", "kyun",
    "kahan", "kaun", "hai", "hain", "tha", "thi", "the", "ho", "hoga", "hogi", "honge",
    "nahi", "nhi", "na", "haan", "ji", "abhi", "tak", "kal", "aaj", "parso", "subah",
    "shaam", "raat", "bhai", "yaar", "dost", "karo", "karna", "kardo", "kijiye", "krdo",
    "diya", "diye", "liya", "liye", "gaya", "gayi", "gaye", "aaya", "aayi", "aaye",
    "milega", "milegi", "mil", "raha", "rahi", "rahe", "paisa", "paise", "rupaye",
    "bahut", "bohot", "zyada", "kam", "accha", "acha", "bura", "theek", "thik",
    "chahiye", "batao", "bataiye", "samajh", "toh", "bhi", "se", "ko", "ka", "ki",
    "ke", "mein", "me", "par", "pe", "aur", "lekin", "magar", "agar", "woh", "yeh",
    "iska", "uska", "sab", "kuch", "koi", "apna", "apni", "jaldi", "dhanyawad", "shukriya",
    "namaste", "kripya", "krpya", "wala", "wali", "wale", "mat", "kar", "rahe",
}

LOCATIONS_LEXICON = {
    "delhi", "new delhi", "mumbai", "bengaluru", "bangalore", "hyderabad", "chennai",
    "kolkata", "pune", "jaipur", "lucknow", "noida", "gurgaon", "gurugram", "india",
    "दिल्ली", "नई दिल्ली", "मुंबई", "बेंगलुरु", "हैदराबाद", "चेन्नई", "कोलकाता", "पुणे",
    "जयपुर", "लखनऊ", "नोएडा", "भारत",
}

ORGS_LEXICON = {
    "openai", "anthropic", "google", "microsoft", "aws", "hdfc", "icici", "sbi",
    "paytm", "flipkart", "amazon", "zomato", "swiggy", "airtel", "jio", "uidai",
    "mass lab", "स्टेट बैंक", "फ्लिपकार्ट", "अमेज़न", "पेटीएम", "एयरटेल", "जियो",
}

PERSONS_LEXICON = {
    "rahul", "priya", "ananya", "rohit", "vikram", "neha", "amit", "sarah", "arjun",
    "राहुल", "प्रिया", "अनन्या", "रोहित", "विक्रम", "नेहा", "अमित", "अर्जुन",
}


def normalize_multilingual_text(text: str) -> dict[str, str]:
    """Normalize text with Unicode NFC while preserving original text and meaningful punctuation."""
    original = text or ""
    normalized = unicodedata.normalize("NFC", original)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    return {"original_text": original, "normalized_text": normalized}


def split_multilingual_sentences(text: str) -> list[str]:
    """Split Hindi, English, and Hinglish text into sentences respecting Devanagari danda (।)."""
    norm = normalize_multilingual_text(text)["normalized_text"]
    if not norm:
        return []
    parts = re.split(r"(?<=[।.!?])\s+", norm)
    return [p.strip() for p in parts if p.strip()]


def tokenize_multilingual(text: str) -> list[str]:
    """Tokenize text preserving Devanagari words with matras, Latin words, and numbers."""
    norm = unicodedata.normalize("NFC", text or "")
    return re.findall(r"[\u0900-\u097F]+|[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)?|[^\w\s]", norm)


def analyze_code_switching(text: str) -> dict[str, Any]:
    """Detect token-level script/language tags and compute Code-Switch Index (CSI)."""
    tokens = tokenize_multilingual(text)
    tagged: list[dict[str, str]] = []
    lang_sequence: list[str] = []
    counts = {"hi-deva": 0, "hi-rom": 0, "en": 0, "num": 0, "punct": 0}

    for tok in tokens:
        if re.search(r"[\u0900-\u097F]", tok):
            tag = "hi-deva"
            lang_sequence.append("hi")
        elif re.fullmatch(r"\d+(?:[.,]\d+)?", tok):
            tag = "num"
        elif re.fullmatch(r"[^\w\s]", tok):
            tag = "punct"
        elif tok.lower() in ROMAN_HINDI_LEXICON:
            tag = "hi-rom"
            lang_sequence.append("hi")
        else:
            tag = "en"
            lang_sequence.append("en")
        counts[tag] += 1
        tagged.append({"token": tok, "tag": tag})

    total_words = counts["hi-deva"] + counts["hi-rom"] + counts["en"]
    switches = sum(
        1 for i in range(1, len(lang_sequence)) if lang_sequence[i] != lang_sequence[i - 1]
    )
    csi = round(switches / max(1, len(lang_sequence) - 1), 4) if len(lang_sequence) > 1 else 0.0

    hi_total = counts["hi-deva"] + counts["hi-rom"]
    en_total = counts["en"]
    if hi_total > 0 and en_total > 0:
        primary = "Hindi-English (Code-Switched)"
        code_switched = True
    elif hi_total > 0:
        primary = "Hindi"
        code_switched = False
    elif en_total > 0:
        primary = "English"
        code_switched = False
    else:
        primary = "Unknown"
        code_switched = False

    return {
        "primary_language": primary,
        "code_switched": code_switched,
        "code_switch_index": csi,
        "switch_count": switches,
        "word_count": total_words,
        "counts": counts,
        "token_tags": tagged,
    }


def extract_entities_rule_based(text: str) -> list[dict[str, Any]]:
    """Extract bilingual Hindi/English entities using patterns and curated gazetteers."""
    entities: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()

    def _add(start: int, end: int, ent_text: str, label: str, conf: float) -> None:
        if (start, end) not in seen_spans:
            seen_spans.add((start, end))
            entities.append(
                {
                    "text": ent_text,
                    "label": label,
                    "start": start,
                    "end": end,
                    "confidence": conf,
                    "source": "Rule-based + Gazetteer",
                }
            )

    # Money / currency
    for m in re.finditer(r"(?:₹|Rs\.?|INR|\$)\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*\s?(?:रुपये|रु\.?|rupees)", text, re.I):
        _add(m.start(), m.end(), m.group(0), "MONEY", 0.94)

    # Dates
    for m in re.finditer(
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?\b",
        text,
        re.I,
    ):
        _add(m.start(), m.end(), m.group(0), "DATE", 0.9)

    # IDs / Order numbers
    for m in re.finditer(r"\b(?:ORD|ID|REF|TXN)[-#]?\d{3,10}\b", text, re.I):
        _add(m.start(), m.end(), m.group(0), "ID_NUM", 0.92)

    # Gazetteer lookup (longest match first)
    lowered = text.lower()
    for lexicon, label, conf in (
        (LOCATIONS_LEXICON, "LOC", 0.88),
        (ORGS_LEXICON, "ORG", 0.88),
        (PERSONS_LEXICON, "PERSON", 0.85),
    ):
        for term in sorted(lexicon, key=len, reverse=True):
            pattern = re.escape(term)
            if re.fullmatch(r"[A-Za-z ]+", term):
                pattern = rf"\b{pattern}\b"
            for m in re.finditer(pattern, lowered if re.fullmatch(r"[A-Za-z ]+", term) else text):
                _add(m.start(), m.end(), text[m.start() : m.end()], label, conf)

    entities.sort(key=lambda e: e["start"])
    return entities


def evaluate_ner(
    reference_entities: list[dict[str, Any]],
    predicted_entities: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute entity-level precision, recall, F1 using (normalized text, label) matching."""
    ref_set = {(str(e["text"]).strip().lower(), str(e["label"]).upper()) for e in reference_entities}
    pred_set = {(str(e["text"]).strip().lower(), str(e["label"]).upper()) for e in predicted_entities}

    tp = len(ref_set & pred_set)
    fp = len(pred_set - ref_set)
    fn = len(ref_set - pred_set)
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else (1.0 if not ref_set else 0.0)
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else (1.0 if not pred_set else 0.0)
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "missed": sorted(list(ref_set - pred_set)),
        "spurious": sorted(list(pred_set - ref_set)),
    }


def detect_linguistic_errors(text: str) -> list[dict[str, str]]:
    """Detect common Hindi/Hinglish linguistic quality issues without mutating original text."""
    findings: list[dict[str, str]] = []
    if "नही " in text or text.endswith("नही"):
        findings.append(
            {
                "error_type": "Spelling / nasalization",
                "severity": "Minor",
                "span": "नही",
                "suggestion": "नहीं",
                "rationale": "Missing anusvara (ँ/ं) on negation particle 'नहीं'.",
            }
        )
    if re.search(r"\b(?:nhi|nahi)\b", text.lower()) and "please" not in text.lower() and "karo" in text.lower():
        findings.append(
            {
                "error_type": "Register / politeness",
                "severity": "Minor",
                "span": "karo",
                "suggestion": "kijiye / please do",
                "rationale": "Imperative 'karo' may sound abrupt in formal customer support.",
            }
        )
    if "मेरा समस्या" in text or "मेरा जानकारी" in text:
        findings.append(
            {
                "error_type": "Gender agreement",
                "severity": "Major",
                "span": "मेरा समस्या/जानकारी",
                "suggestion": "मेरी समस्या / मेरी जानकारी",
                "rationale": "Feminine noun requires feminine possessive 'मेरी'.",
            }
        )
    if "मेरे को" in text or "तेरे को" in text:
        findings.append(
            {
                "error_type": "Nonstandard case marking",
                "severity": "Minor",
                "span": "मेरे को",
                "suggestion": "मुझे",
                "rationale": "Colloquial dative construction; standard Hindi uses 'मुझे'.",
            }
        )
    if text and not re.search(r"[।.!?]$", text.strip()):
        findings.append(
            {
                "error_type": "Punctuation",
                "severity": "Minor",
                "span": "(end of sentence)",
                "suggestion": "Add । or . or ?",
                "rationale": "Sentence lacks terminal punctuation.",
            }
        )
    return findings


_TRAINING_CORPUS: list[tuple[str, str, str]] = [
    ("मेरा ऑर्डर अभी तक नहीं आया है, बहुत देर हो गई", "Complaint", "Negative"),
    ("My order is still delayed and nobody is replying", "Complaint", "Negative"),
    ("Mera refund abhi tak nahi aaya hai, please check", "Complaint", "Negative"),
    ("App crash ho raha hai baar baar payment karte waqt", "Complaint", "Negative"),
    ("आपकी सेवा बहुत खराब है, पैसा कट गया पर टिकट नहीं मिला", "Complaint", "Negative"),
    ("कृपया मेरा पासवर्ड रीसेट करने में मदद करें", "Request for Assistance", "Neutral"),
    ("Please help me update my registered mobile number", "Request for Assistance", "Neutral"),
    ("Kripya mera address change kar dijiye account mein", "Request for Assistance", "Neutral"),
    ("Can you share the invoice copy for order ORD-4421?", "Information Request", "Neutral"),
    ("मुझे रिफंड कब तक मिलेगा, कृपया बताएं?", "Information Request", "Neutral"),
    ("What is the status of my KYC verification?", "Information Request", "Neutral"),
    ("Kal ka appointment timing kya hai Delhi clinic mein?", "Information Request", "Neutral"),
    ("बहुत अच्छी सर्विस है, टीम ने समस्या तुरंत हल की", "Appreciation", "Positive"),
    ("Thank you so much, the support team resolved it fast!", "Appreciation", "Positive"),
    ("Bahut badhiya experience raha aapke saath, dhanyawad", "Appreciation", "Positive"),
    ("Audio quality achhi hai par Hindi transcript thoda slow tha", "Feedback", "Neutral"),
    ("The dashboard layout is clean and easy to navigate", "Feedback", "Positive"),
    ("नमस्ते, आज मौसम काफी अच्छा है", "General Conversation", "Neutral"),
    ("Hello team, I am testing the multilingual pipeline today", "General Conversation", "Neutral"),
]


@lru_cache(maxsize=1)
def _get_classical_classifiers() -> dict[str, Any]:
    """Train lightweight char-ngram TF-IDF + LogisticRegression models on first use."""
    texts = [t for t, _, _ in _TRAINING_CORPUS]
    intents = [i for _, i, _ in _TRAINING_CORPUS]
    sentiments = [s for _, _, s in _TRAINING_CORPUS]

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1)
    X = vectorizer.fit_transform(texts)

    intent_clf = LogisticRegression(max_iter=500, C=2.0)
    intent_clf.fit(X, intents)

    sent_clf = LogisticRegression(max_iter=500, C=2.0)
    sent_clf.fit(X, sentiments)

    return {
        "vectorizer": vectorizer,
        "intent_clf": intent_clf,
        "sent_clf": sent_clf,
    }


def classify_multilingual_text(text: str) -> dict[str, Any]:
    """Predict intent and sentiment using lightweight char-ngram TF-IDF + LogisticRegression."""
    models = _get_classical_classifiers()
    vec = models["vectorizer"].transform([text or ""])
    intent_probs = models["intent_clf"].predict_proba(vec)[0]
    sent_probs = models["sent_clf"].predict_proba(vec)[0]

    intent_idx = int(np.argmax(intent_probs))
    sent_idx = int(np.argmax(sent_probs))

    return {
        "intent": str(models["intent_clf"].classes_[intent_idx]),
        "intent_confidence": round(float(intent_probs[intent_idx]), 4),
        "sentiment": str(models["sent_clf"].classes_[sent_idx]),
        "sentiment_confidence": round(float(sent_probs[sent_idx]), 4),
        "model_type": "Classical ML (Char-Ngram TF-IDF + LogisticRegression)",
    }


def evaluate_classification(
    y_true: list[str], y_pred: list[str]
) -> dict[str, Any]:
    """Compute Accuracy, macro Precision, Recall, F1, and confusion matrix."""
    if not y_true:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "labels": [], "confusion_matrix": []}
    labels = sorted(list(set(y_true) | set(y_pred)))
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "accuracy": round(acc, 4),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "labels": labels,
        "confusion_matrix": cm,
    }


def compute_semantic_similarity(text_a: str, text_b: str) -> dict[str, Any]:
    """Compute multilingual semantic similarity combining char-ngram TF-IDF and token overlap."""
    a = normalize_multilingual_text(text_a)["normalized_text"]
    b = normalize_multilingual_text(text_b)["normalized_text"]
    if not a or not b:
        return {
            "cosine_similarity": 0.0,
            "jaccard_overlap": 0.0,
            "combined_score": 0.0,
            "method": "Char-Ngram TF-IDF Cosine + Lexical Jaccard",
        }

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    mat = vec.fit_transform([a.lower(), b.lower()])
    cos_sim = float((mat[0] @ mat[1].T).toarray()[0][0])

    tok_a = set(t.lower() for t in tokenize_multilingual(a) if re.search(r"[\w\u0900-\u097F]", t))
    tok_b = set(t.lower() for t in tokenize_multilingual(b) if re.search(r"[\w\u0900-\u097F]", t))
    jaccard = len(tok_a & tok_b) / float(len(tok_a | tok_b)) if (tok_a | tok_b) else 0.0

    combined = round(0.7 * cos_sim + 0.3 * jaccard, 4)
    return {
        "cosine_similarity": round(cos_sim, 4),
        "jaccard_overlap": round(jaccard, 4),
        "combined_score": combined,
        "method": "Char-Ngram TF-IDF Cosine + Lexical Jaccard",
    }
