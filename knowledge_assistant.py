

import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_knowledge_base(path="knowledge_base.json"):
    with open(path, "r") as f:
        return json.load(f)


def retrieve_relevant_knowledge(question, knowledge_base, top_k=3):
    """RETRIEVAL step: TF-IDF similarity between the question and knowledge base entries."""
    corpus = [question] + [kb["topic"] + " " + kb["content"] for kb in knowledge_base]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)

    question_vector = tfidf_matrix[0]
    kb_vectors = tfidf_matrix[1:]

    similarities = cosine_similarity(question_vector, kb_vectors)[0]
    ranked_indices = similarities.argsort()[::-1][:top_k]

    return [knowledge_base[i] for i in ranked_indices]


def generate_answer(question, retrieved_knowledge, api_key, resume_text=None):
    """
    GENERATION step. If no API key, just returns the retrieved knowledge
    chunks as a plain-text answer. If a key is available, an LLM crafts a
    direct, conversational answer grounded in that knowledge (and the
    resume, if provided, for personalized answers).
    """
    if not api_key:
        return "\n\n".join(f"[{kb['topic']}] {kb['content']}" for kb in retrieved_knowledge)

    import openai
    client = openai.OpenAI(api_key=api_key)

    knowledge_context = "\n".join(f"- {kb['content']}" for kb in retrieved_knowledge)
    resume_context = f"\nCandidate's resume:\n{resume_text[:2000]}\n" if resume_text else ""

    prompt = f"""You are a resume and career knowledge assistant.

Relevant knowledge base context:
{knowledge_context}
{resume_context}
User's question: {question}

Answer the question directly and practically in 3-5 sentences, grounded in
the knowledge base context above. If the resume is provided and relevant to
the question, personalize your answer to it."""

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=250,
        temperature=0.3,
    )
    return response.choices[0].message.content


def ask_knowledge_assistant(question, api_key=None, resume_text=None, knowledge_base_path="knowledge_base.json"):
    """Main entry point the Streamlit app calls."""
    knowledge_base = load_knowledge_base(knowledge_base_path)
    retrieved = retrieve_relevant_knowledge(question, knowledge_base)
    answer = generate_answer(question, retrieved, api_key, resume_text)
    return answer, retrieved
