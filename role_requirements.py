

ROLE_REQUIREMENTS = {
    "AI/ML Developer": [
        "Python", "Machine Learning", "Deep Learning", "Pandas", "NumPy",
        "Scikit-Learn", "NLP", "Computer Vision", "OpenCV", "TensorFlow",
        "PyTorch", "Embeddings", "RAG", "OpenAI API", "Model Evaluation"
    ],
    "Data Analyst": [
        "SQL", "Python", "Excel", "Tableau", "Power BI", "Pandas", "NumPy",
        "Data Visualization", "Data Cleaning", "Statistics", "Reporting",
        "Business Intelligence", "Dashboards"
    ],
    "Data Scientist": [
        "Python", "Pandas", "NumPy", "Scikit-Learn", "Machine Learning",
        "Deep Learning", "Statistics", "NLP", "Data Cleaning",
        "Feature Engineering", "Model Deployment"
    ],
    "Backend Developer": [
        "Python", "SQL", "Flask", "Django", "FastAPI", "REST API",
        "PostgreSQL", "MySQL", "MongoDB", "Git", "Authentication",
        "Microservices", "Docker", "API Design"
    ],
    "Frontend Developer": [
        "HTML", "CSS", "JavaScript", "React", "TypeScript", "Redux",
        "Tailwind CSS", "REST API", "Responsive Design", "Git"
    ],
    "Full Stack Developer": [
        "HTML", "CSS", "JavaScript", "React", "Node.js", "Express",
        "REST API", "SQL", "MongoDB", "Git", "Docker", "Authentication"
    ],
    "Software Engineer": [
        "Python", "Java", "Data Structures", "Algorithms", "OOP", "Git",
        "SQL", "System Design", "Testing", "Debugging"
    ],
}


def role_to_pseudo_jd(role_name):
    """
    Converts a predefined role's skill checklist into a synthetic job
    description string, so it can flow through the same pipeline as a
    pasted JD (ATS scoring, prep roadmap, question generation).
    """
    skills = ROLE_REQUIREMENTS.get(role_name, [])
    if not skills:
        return ""
    return (
        f"We are looking for a {role_name}. "
        f"Required skills: {', '.join(skills)}. "
        f"The ideal candidate should have hands-on experience with these tools and technologies."
    )
