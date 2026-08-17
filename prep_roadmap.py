


import re
from skill_examples import get_example_bullets_for_gaps


SKILL_VOCAB = [
    "python", "sql", "java", "javascript", "c++", "html", "css",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch",
    "flask", "django", "streamlit", "fastapi",
    "opencv", "yolo", "computer vision", "image processing",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "rag", "retrieval-augmented generation", "embeddings", "llm", "openai",
    "tf-idf", "cosine similarity", "vector database",
    "rest api", "api integration", "git", "github", "docker", "kubernetes",
    "aws", "azure", "gcp", "cloud",
    "excel", "power bi", "tableau", "data visualization",
    "data analysis", "data structures", "algorithms", "oop",
    "database", "mysql", "postgresql", "mongodb", "nosql",
    "pytesseract", "ocr", "regex",
    "agile", "scrum", "communication", "problem solving", "leadership",
]


def extract_jd_skills(job_description):
    """
    Extracts known technical/soft skills from a job description by matching
    against a curated vocabulary (not raw word-splitting), so results are
    clean skill terms rather than generic English words.
    """
    jd_lower = job_description.lower()
    found = [skill for skill in SKILL_VOCAB if skill in jd_lower]
    return found


def analyze_gap(resume_text, job_description):
    """Splits JD-required skills into ones the resume already covers vs missing."""
    resume_lower = resume_text.lower()
    jd_skills = extract_jd_skills(job_description)

    strengths = [s for s in jd_skills if s in resume_lower]
    gaps = [s for s in jd_skills if s not in resume_lower]

    return strengths, gaps


def build_phased_plan(strengths, gaps):
    """
    Rule-based phased roadmap — always available, no API key needed.
    Reads like a flowchart: sequential phases, each with clear focus.
    """
    # keep the plan focused — cap lists so it stays readable
    top_strengths = strengths[:8]
    top_gaps = gaps[:10]

    plan = {
        "Phase 1: Quick Revision (Day 1)": {
            "focus": "Revise what you already have — don't relearn, just refresh.",
            "items": top_strengths if top_strengths else ["No strong keyword overlaps found — start with Phase 2 directly."],
        },
        "Phase 2: Close the Gaps (Day 2-4)": {
            "focus": "Study/practice the skills the JD asks for that aren't clearly on your resume yet.",
            "items": top_gaps if top_gaps else ["No major gaps found — your resume already aligns well with this JD."],
        },
        "Phase 3: Apply It (Day 5)": {
            "focus": "Build or update a small project/example touching the gap-skills above, even a mini version.",
            "items": [
                "Pick 1-2 gap skills and build a tiny working example (even 20-30 lines of code).",
                "Be ready to explain WHY each tool/technique was chosen, not just that you used it.",
            ],
        },
        "Phase 4: Mock Interview (Day 6-7)": {
            "focus": "Practice explaining your projects and these skills out loud, under light pressure.",
            "items": [
                "Do a mock walkthrough of each project, focusing on the gap-skills if you added them.",
                "Practice the 'why this tool over an alternative' question for each key technology.",
                "Review common interview questions for this specific role.",
            ],
        },
    }
    return plan


def generate_roadmap_with_llm(resume_text, job_description, strengths, gaps, api_key):
    """
    Optional: LLM-personalized day-by-day roadmap instead of the generic
    rule-based phases. Only runs if an API key is provided.
    """
    if not api_key:
        return None

    import openai
    client = openai.OpenAI(api_key=api_key)

    prompt = f"""A candidate is preparing for a specific role. Here's the context:

Resume (summary):
{resume_text[:2000]}

Job description:
{job_description[:1500]}

Skills already covered (from resume): {', '.join(strengths[:10]) if strengths else 'none clearly matched'}
Skills likely missing/needs work: {', '.join(gaps[:10]) if gaps else 'none major'}

Create a day-by-day preparation roadmap (5-7 days) for this candidate to prepare
for this specific role at this company. Structure it as clear phases/days with
short bullet points under each — what to study, what to practice, and what to
revise. Keep it concise and actionable, like a flowchart a candidate can follow."""

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.4,
    )
    return response.choices[0].message.content


def generate_prep_roadmap(resume_text, job_description, api_key=None):
    """Main entry point the Streamlit app calls."""
    strengths, gaps = analyze_gap(resume_text, job_description)
    rule_based_plan = build_phased_plan(strengths, gaps)
    llm_plan = generate_roadmap_with_llm(resume_text, job_description, strengths, gaps, api_key)
    example_bullets = get_example_bullets_for_gaps(gaps)

    return {
        "strengths": strengths,
        "gaps": gaps,
        "example_bullets": example_bullets,
        "rule_based_plan": rule_based_plan,
        "llm_plan": llm_plan,
    }
