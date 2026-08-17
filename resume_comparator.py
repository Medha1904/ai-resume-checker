

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def compare_resumes_tfidf(resumes, job_description):
    """
    Fallback comparison using TF-IDF (no API key needed).
    `resumes` is a dict: {candidate_name: resume_text}
    Returns a list of (candidate_name, similarity_score) sorted descending.
    """
    names = list(resumes.keys())
    texts = list(resumes.values())

    corpus = [job_description] + texts
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)

    jd_vector = tfidf_matrix[0]
    resume_vectors = tfidf_matrix[1:]

    similarities = cosine_similarity(jd_vector, resume_vectors)[0]

    ranked = sorted(zip(names, similarities), key=lambda x: x[1], reverse=True)
    return [(name, round(float(score) * 100, 1)) for name, score in ranked]


def compare_resumes_semantic(resumes, job_description, api_key):
    """
    Semantic comparison using OpenAI embeddings (requires API key).
    Same input/output shape as compare_resumes_tfidf.
    """
    import openai

    client = openai.OpenAI(api_key=api_key)

    def embed(text):
        response = client.embeddings.create(input=text[:4000], model="text-embedding-ada-002")
        return response.data[0].embedding

    jd_embedding = embed(job_description)

    scored = []
    for name, text in resumes.items():
        resume_embedding = embed(text)
        sim = cosine_similarity([jd_embedding], [resume_embedding])[0][0]
        scored.append((name, round(float(sim) * 100, 1)))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def rank_candidates(resumes, job_description, api_key=None, use_semantic=False):
    """
    Main entry point. Ranks candidates by fit to the job description.
    Uses semantic embeddings if requested and an API key is available,
    otherwise falls back to TF-IDF similarity.
    """
    if use_semantic and api_key:
        return compare_resumes_semantic(resumes, job_description, api_key), "semantic"
    return compare_resumes_tfidf(resumes, job_description), "tfidf"
