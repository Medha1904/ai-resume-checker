

SKILL_BULLET_EXAMPLES = {
    "python": "Built a [project name] using Python to automate/analyze [specific task].",
    "sql": "Wrote SQL queries with joins and window functions to extract and analyze [specific dataset].",
    "opencv": "Used OpenCV to preprocess video/image frames for a [specific detection/analysis] pipeline.",
    "yolo": "Implemented YOLOv8 for real-time object detection in a [specific use case] project.",
    "computer vision": "Built a computer vision pipeline to detect/classify [specific objects] from images or video.",
    "machine learning": "Trained a machine learning model to predict/classify [specific outcome], achieving [metric].",
    "deep learning": "Built a deep learning model using [framework] for [specific task], improving accuracy by [X%].",
    "nlp": "Built an NLP pipeline to process and analyze [specific text data], such as multilingual queries.",
    "rag": "Implemented a RAG pipeline combining embeddings-based retrieval with an LLM to answer questions grounded in [specific data source].",
    "embeddings": "Used embeddings (e.g. OpenAI's text-embedding-ada-002) with cosine similarity to retrieve relevant context for [specific use case].",
    "flask": "Built a Flask web application to serve [specific feature], with routes for [specific functionality].",
    "streamlit": "Built an interactive Streamlit dashboard to visualize [specific data/insights] for end users.",
    "pandas": "Used Pandas to clean, transform, and analyze [specific dataset], handling missing values and outliers.",
    "docker": "Containerized a [specific application] using Docker for consistent deployment across environments.",
    "git": "Used Git for version control across a [specific project], managing branches and pull requests.",
    "power bi": "Built Power BI dashboards to visualize [specific KPIs] for stakeholder reporting.",
    "tableau": "Created Tableau dashboards to track [specific metrics] and support data-driven decisions.",
    "rest api": "Designed and consumed REST APIs to integrate [specific service] into a [specific application].",
    "react": "Built reusable React components for [specific feature] in a [specific application].",
    "javascript": "Used JavaScript to implement [specific interactive feature] on the frontend.",
    "pytesseract": "Used Pytesseract (OCR) to extract text from [specific image type], such as license plates or scanned documents.",
}

GENERIC_TEMPLATE = "Gained hands-on experience with {skill} through a project involving [specific task] — add a concrete example if you have one."


def get_example_bullet(skill):
    """Returns a concrete example bullet for a skill, or a generic template if not curated."""
    skill_lower = skill.lower().strip()
    if skill_lower in SKILL_BULLET_EXAMPLES:
        return SKILL_BULLET_EXAMPLES[skill_lower]
    return GENERIC_TEMPLATE.format(skill=skill)


def get_example_bullets_for_gaps(gap_skills):
    """Returns a dict of {skill: example_bullet} for a list of gap skills."""
    return {skill: get_example_bullet(skill) for skill in gap_skills}
