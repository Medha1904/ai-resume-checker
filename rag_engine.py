

import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_question_bank(path="question_bank.json"):
    with open(path, "r") as f:
        return json.load(f)


def retrieve_relevant_questions(resume_text, question_bank, top_k=10, job_description=None):
    """
    RETRIEVAL step using TF-IDF (classic, no API key required).

    TF-IDF turns the resume text (and, if provided, the job description) and
    every question in the bank into sparse vectors based on word importance,
    then cosine similarity ranks the questions most textually/topically
    related to the resume AND the specific role being hired for.

    Including the job description in the query text means retrieved
    questions skew toward what THIS role cares about, not just generic
    topics mentioned anywhere in the resume.
    """
    query_text = resume_text
    if job_description and job_description.strip():
        query_text = resume_text + " " + job_description

    corpus = [query_text] + [q["question"] + " " + q["tag"] for q in question_bank]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)

    query_vector = tfidf_matrix[0]
    question_vectors = tfidf_matrix[1:]

    similarities = cosine_similarity(query_vector, question_vectors)[0]

    ranked_indices = similarities.argsort()[::-1][:top_k]
    top_questions = [question_bank[i] for i in ranked_indices]
    return top_questions


def retrieve_with_openai_embeddings(resume_text, question_bank, api_key, top_k=10):
    """
    OPTIONAL alternative RETRIEVAL step using OpenAI embeddings instead of
    TF-IDF. More semantic (understands meaning, not just keyword overlap),
    but requires an API key and costs money per call.
    """
    import openai
    import numpy as np

    client = openai.OpenAI(api_key=api_key)

    def embed(text):
        response = client.embeddings.create(input=text, model="text-embedding-ada-002")
        return response.data[0].embedding

    resume_embedding = embed(resume_text)
    scored = []
    for q in question_bank:
        q_embedding = embed(q["question"] + " " + q["tag"])
        sim = cosine_similarity([resume_embedding], [q_embedding])[0][0]
        scored.append((sim, q))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [q for _, q in scored[:top_k]]


def generate_personalized_questions(resume_text, retrieved_questions, api_key, job_description=None):
    """
    GENERATION step. Combines the resume + retrieved bank questions (and,
    if provided, the job description) into a prompt, asks an LLM to
    personalize them into 10 final interview questions specific to this
    candidate AND this role.

    If no API key is provided, this step is skipped and the raw retrieved
    questions are returned instead (still grounded, just not personalized).
    """
    if not api_key:
        return [q["question"] for q in retrieved_questions]

    import openai
    client = openai.OpenAI(api_key=api_key)

    bank_context = "\n".join(f"- {q['question']}" for q in retrieved_questions)
    jd_context = f"\nJob description for the role:\n{job_description[:1500]}\n" if job_description else ""

    prompt = f"""You are an interview preparation assistant.

Resume content:
{resume_text[:3000]}
{jd_context}
Below are candidate interview questions retrieved from a verified question bank,
relevant to this resume{" and this specific role" if job_description else ""}:
{bank_context}

Personalize and refine these into exactly 10 interview questions that a
technical interviewer would realistically ask THIS candidate{" for THIS specific role" if job_description else ""},
based on their specific skills and projects. Number them 1-10."""

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=600,
        temperature=0.4,
    )
    text = response.choices[0].message.content
    questions = [line.strip() for line in text.split("\n") if line.strip()]
    return questions


def get_top_questions(resume_text, api_key=None, top_k=10, question_bank_path="question_bank.json", job_description=None):
    """
    Main pipeline function the Streamlit app calls.
    Retrieval always runs (TF-IDF by default), biased toward the job
    description if one is provided. Generation personalizes the output
    only if an API key is available.
    """
    question_bank = load_question_bank(question_bank_path)
    retrieved = retrieve_relevant_questions(resume_text, question_bank, top_k=top_k, job_description=job_description)
    final_questions = generate_personalized_questions(resume_text, retrieved, api_key, job_description=job_description)
    return final_questions, retrieved
