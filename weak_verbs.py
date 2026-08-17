

import re

# Common weak verbs -> suggested stronger alternatives
WEAK_VERB_MAP = {
    "helped": ["led", "drove", "facilitated", "supported"],
    "worked on": ["built", "developed", "engineered", "implemented"],
    "did": ["executed", "delivered", "completed", "performed"],
    "made": ["built", "created", "designed", "developed"],
    "responsible for": ["owned", "managed", "led", "directed"],
    "involved in": ["contributed to", "drove", "participated in and delivered"],
    "handled": ["managed", "resolved", "oversaw", "coordinated"],
    "used": ["leveraged", "applied", "utilized", "employed"],
    "assisted": ["supported", "collaborated on", "contributed to"],
    "got": ["achieved", "obtained", "secured", "earned"],
    "tried to": ["worked to", "aimed to", "set out to"],
    "good knowledge of": ["proficient in", "skilled in", "experienced with"],
    "participated in": ["contributed to", "played a key role in"],
}


def detect_weak_verbs(resume_text):
    """
    Scans resume text for weak verbs/phrases (case-insensitive) and returns
    a list of findings, each with the weak phrase found and suggested
    stronger alternatives.
    """
    text_lower = resume_text.lower()
    findings = []

    for weak_phrase, alternatives in WEAK_VERB_MAP.items():
        # word-boundary aware search so "did" doesn't match inside "guided"
        pattern = r"\b" + re.escape(weak_phrase) + r"\b"
        matches = list(re.finditer(pattern, text_lower))
        if matches:
            findings.append({
                "weak_phrase": weak_phrase,
                "occurrences": len(matches),
                "suggested_alternatives": alternatives,
            })

    return findings


def get_verb_report(resume_text):
    """
    Produces a summary report: how many weak verbs found, and a clean
    list of suggestions ready to display in the UI.
    """
    findings = detect_weak_verbs(resume_text)
    total_occurrences = sum(f["occurrences"] for f in findings)

    return {
        "total_weak_phrases_found": len(findings),
        "total_occurrences": total_occurrences,
        "findings": findings,
        "is_clean": len(findings) == 0,
    }
