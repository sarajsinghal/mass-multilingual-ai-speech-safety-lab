"""Tests for Multilingual Hindi-English NLP & Language Quality engine."""

from __future__ import annotations

from mass_lab.engines.nlp_engine import (
    analyze_code_switching,
    classify_multilingual_text,
    compute_semantic_similarity,
    detect_linguistic_errors,
    evaluate_classification,
    evaluate_ner,
    extract_entities_rule_based,
    normalize_multilingual_text,
    split_multilingual_sentences,
)


def test_unicode_preservation_and_sentence_split() -> None:
    raw = "मेरा ऑर्डर अभी तक नहीं आया है। Please check status!"
    norm = normalize_multilingual_text(raw)
    assert norm["original_text"] == raw
    assert "नहीं" in norm["normalized_text"]

    sents = split_multilingual_sentences(raw)
    assert len(sents) == 2


def test_code_switching_and_error_detection() -> None:
    text = "Mera order abhi tak deliver nahi hua hai, please check!"
    cs = analyze_code_switching(text)
    assert cs["code_switched"] is True
    assert cs["code_switch_index"] > 0.0

    hindi_err = "आपकी टीम ने मेरा समस्या हल नही किया"
    errs = detect_linguistic_errors(hindi_err)
    types = {e["error_type"] for e in errs}
    assert "Spelling / nasalization" in types
    assert "Gender agreement" in types


def test_ner_classification_and_similarity() -> None:
    text = "Rahul booked a ticket to Mumbai via Google for ₹4500 on 12/05/2026."
    preds = extract_entities_rule_based(text)
    refs = [
        {"text": "Rahul", "label": "PERSON"},
        {"text": "Mumbai", "label": "LOC"},
        {"text": "Google", "label": "ORG"},
        {"text": "₹4500", "label": "MONEY"},
        {"text": "12/05/2026", "label": "DATE"},
    ]
    scores = evaluate_ner(refs, preds)
    assert scores["f1"] == 1.0

    clf = classify_multilingual_text("मेरा ऑर्डर अभी तक नहीं आया है, बहुत देर हो गई")
    assert clf["intent"] == "Complaint"
    assert clf["sentiment"] == "Negative"

    cm = evaluate_classification(["Complaint", "Appreciation"], ["Complaint", "Appreciation"])
    assert cm["accuracy"] == 1.0

    sim_same = compute_semantic_similarity("मेरा रिफंड कब मिलेगा", "मेरा रिफंड कब मिलेगा")
    sim_diff = compute_semantic_similarity("मेरा रिफंड कब मिलेगा", "Today the weather is sunny")
    assert sim_same["combined_score"] > sim_diff["combined_score"]
