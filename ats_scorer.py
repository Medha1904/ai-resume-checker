

import re
from resume_parser import split_into_sections

# A general fallback keyword list used when no job description is provided.
# In a real ATS, this would come from the job posting itself.
GENERAL_KEYWORDS = [
    "python", "sql", "machine learning", "data analysis", "communication",
    "teamwork", "problem solving", "project", "leadership", "analytics",
    "excel", "pandas", "numpy", "api", "database", "cloud", "git"
]

REQUIRED_SECTIONS = ["skills", "experience", "education", "projects"]


def score_sections(text):
    """30 points max. Checks presence of key resume sections."""
    sections = split_into_sections(text)
    present = sum(1 for s in REQUIRED_SECTIONS if sections.get(s, False))
    score = (present / len(REQUIRED_SECTIONS)) * 30
    missing = [s for s in REQUIRED_SECTIONS if not sections.get(s, False)]
    return round(score, 1), missing


def score_keywords(text, job_description=None):
    """
    40 points max. Compares resume text against either:
    - a provided job description (keyword overlap), or
    - the general fallback keyword list.
    """
    text_lower = text.lower()

    if job_description and job_description.strip():
        # Extract simple keywords from the job description (words > 3 chars, deduped)
        jd_words = re.findall(r"[a-zA-Z]{4,}", job_description.lower())
        keywords = list(set(jd_words))
    else:
        keywords = GENERAL_KEYWORDS

    matched = [kw for kw in keywords if kw in text_lower]
    match_ratio = len(matched) / len(keywords) if keywords else 0
    score = match_ratio * 40
    return round(score, 1), matched, keywords


def score_formatting(text):
    """
    30 points max. Simple heuristics for ATS-friendliness:
    - Reasonable length (not too short, not too long)
    - Presence of bullet-style separators (helps ATS parsing)
    - No excessive special characters (tables/graphics often break ATS parsers)
    """
    score = 0
    notes = []

    word_count = len(text.split())
    if 250 <= word_count <= 900:
        score += 15
    else:
        notes.append(f"Resume length is {word_count} words (ideal: 250-900).")

    # crude bullet/structure check
    if re.search(r"[•\-\u2022]", text) or text.count(".") > 15:
        score += 10
    else:
        notes.append("Consider using bullet points for better ATS parsing.")

    special_char_ratio = len(re.findall(r"[^a-zA-Z0-9\s.,\-•]", text)) / max(len(text), 1)
    if special_char_ratio < 0.02:
        score += 5
    else:
        notes.append("High number of special characters/symbols detected — may confuse ATS parsers.")

    return round(score, 1), notes


def score_keywords_semantic(text, job_description, api_key):
    """
    40 points max. SEMANTIC version of keyword scoring, using OpenAI
    embeddings + cosine similarity instead of exact keyword string matching.

    Why this matters: exact keyword matching misses paraphrases. A resume
    that says "programming in Python" would NOT match a job description
    keyword "Python programmer" under plain string matching, but semantic
    embeddings correctly recognize these as related concepts.

    Falls back to the plain keyword-based score() if no API key is given,
    or if the job description is empty (nothing meaningful to compare).
    """
    if not api_key or not job_description or not job_description.strip():
        return None  # caller should fall back to score_keywords()

    import openai
    from sklearn.metrics.pairwise import cosine_similarity

    client = openai.OpenAI(api_key=api_key)

    def embed(t):
        response = client.embeddings.create(input=t, model="text-embedding-ada-002")
        return response.data[0].embedding

    resume_embedding = embed(text[:4000])
    jd_embedding = embed(job_description[:4000])

    similarity = cosine_similarity([resume_embedding], [jd_embedding])[0][0]
    # similarity is roughly 0-1; scale to 0-40 points
    score = round(similarity * 40, 1)
    return score


def explain_score(result, api_key):
    """
    Uses an LLM to turn the raw numeric score breakdown into a short,
    human-readable explanation of WHY the resume scored the way it did,
    and what would most improve it.

    Returns None if no API key is provided (feature is optional).
    """
    if not api_key:
        return None

    import openai
    client = openai.OpenAI(api_key=api_key)

    prompt = f"""A resume received this ATS score breakdown:
- Total score: {result['total_score']}/100
- Section completeness: {result['section_score']}/30 (missing: {result['missing_sections']})
- Keyword match: {result['keyword_score']}/40 ({len(result['matched_keywords'])}/{result['total_keywords_checked']} matched)
- Formatting: {result['format_score']}/30 (notes: {result['format_notes']})

In 3-4 sentences, explain in plain language why the resume scored this way,
and give the single most impactful change the candidate could make to
improve the score."""

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
        temperature=0.3,
    )
    return response.choices[0].message.content


def generate_improvement_suggestions(result):
    """
    Rule-based, always-available improvement suggestions — no API key needed.
    Looks at each component of the score and produces concrete, actionable
    advice based on what's actually missing/weak.
    """
    suggestions = []

    # Section-based suggestions
    if result["missing_sections"]:
        for section in result["missing_sections"]:
            suggestions.append(
                f"Add a clear **{section.title()}** section — ATS systems specifically look "
                f"for standard section headers to parse resumes correctly."
            )

    # Keyword-based suggestions
    if result["keyword_score"] < 20:
        suggestions.append(
            "Your keyword match is low. Review the job description and naturally include "
            "more of the specific tools, skills, and technologies it mentions — as long as "
            "you can genuinely defend them in an interview."
        )
    elif result["keyword_score"] < 30:
        suggestions.append(
            "Keyword match is moderate. Consider adding 2-3 more relevant skills/tools "
            "from the job description if you have genuine experience with them."
        )

    # Formatting-based suggestions (reuse existing format_notes, just relabel)
    for note in result["format_notes"]:
        suggestions.append(note)

    # Overall score band suggestion
    if result["total_score"] < 50:
        suggestions.append(
            "Overall score is on the lower side — prioritize fixing missing sections first, "
            "since that has the single biggest impact on ATS score."
        )
    elif result["total_score"] < 75:
        suggestions.append(
            "You're in a decent range — focus on keyword alignment with the specific "
            "job description to push the score higher."
        )
    else:
        suggestions.append("Strong score — resume is well-structured and ATS-friendly.")

    return suggestions


def generate_hiring_recommendation(result):
    """
    Interviewer-facing output: unlike generate_improvement_suggestions() (which
    coaches the candidate), this gives the INTERVIEWER a decision-support view —
    strengths that support hiring, concerns that support rejection/caution, and
    an overall recommendation label. The interviewer still makes the final call;
    this just organizes the evidence on both sides.
    """
    strengths = []
    concerns = []

    # Section-based evidence
    if not result["missing_sections"]:
        strengths.append("All key resume sections (Skills, Experience, Education, Projects) are present.")
    else:
        concerns.append(
            f"Missing section(s): {', '.join(result['missing_sections'])} — "
            f"may indicate incomplete experience/documentation, or just a resume gap worth probing in interview."
        )

    # Keyword/skill-match evidence
    if result["keyword_score"] >= 30:
        strengths.append(
            f"Strong alignment with role requirements "
            f"({len(result['matched_keywords'])}/{result['total_keywords_checked']} key skills matched)."
        )
    elif result["keyword_score"] >= 15:
        concerns.append(
            "Moderate skill alignment with the job description — some required skills may be "
            "missing or not clearly stated. Worth verifying in the technical round."
        )
    else:
        concerns.append(
            "Low skill alignment with the job description — resume does not clearly demonstrate "
            "most of the required skills for this role."
        )

    # Formatting evidence
    if not result["format_notes"]:
        strengths.append("Resume is well-formatted and ATS-friendly.")
    else:
        for note in result["format_notes"]:
            concerns.append(note)

    # Overall recommendation label based on total score
    if result["total_score"] >= 75:
        recommendation = "Strong Fit — Recommend proceeding to interview"
    elif result["total_score"] >= 50:
        recommendation = "Moderate Fit — Proceed with caution, probe gaps in interview"
    else:
        recommendation = "Weak Fit — Consider rejection, unless other factors (referral, niche skill) apply"

    return {
        "recommendation": recommendation,
        "strengths": strengths,
        "concerns": concerns,
    }


def compute_ats_score(text, job_description=None, api_key=None, use_semantic=False):
    """Main entry point: returns total score (0-100) and a breakdown."""
    section_score, missing_sections = score_sections(text)

    keyword_score = None
    matched_keywords = []
    all_keywords = []

    if use_semantic:
        keyword_score = score_keywords_semantic(text, job_description, api_key)

    if keyword_score is None:
        # fallback: plain keyword matching (no API key, or semantic disabled)
        keyword_score, matched_keywords, all_keywords = score_keywords(text, job_description)

    format_score, format_notes = score_formatting(text)

    total = round(section_score + keyword_score + format_score, 1)

    result = {
        "total_score": total,
        "section_score": section_score,
        "missing_sections": missing_sections,
        "keyword_score": keyword_score,
        "matched_keywords": matched_keywords,
        "total_keywords_checked": len(all_keywords),
        "format_score": format_score,
        "format_notes": format_notes,
        "used_semantic_matching": use_semantic and api_key is not None,
    }

    # Always-available rule-based suggestions (no API key needed)
    result["suggestions"] = generate_improvement_suggestions(result)
    # Interviewer-facing decision support (strengths/concerns/recommendation)
    result["hiring_view"] = generate_hiring_recommendation(result)
    # Optional deeper AI explanation (only if API key provided)
    result["explanation"] = explain_score(result, api_key)
    return result
