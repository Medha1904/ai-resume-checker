"""
topic_analyzer.py

Lets a user (candidate or interviewer) type any topic/tag (e.g. "Python",
"leadership", "SQL") and get back the relevant excerpt(s) from the resume,
plus an optional AI-generated summary of how strong that topic appears to be.

Retrieval here is simple substring/sentence matching (fast, free, no API key
needed) followed by optional LLM summarization if a key is available.
"""

import re


def find_relevant_excerpts(resume_text, topic, window=1):
   
    
    sentences = re.split(r"(?<=[.!?])\s+", resume_text)
    topic_lower = topic.lower()

    matches = []
    for i, sentence in enumerate(sentences):
        if topic_lower in sentence.lower():
            start = max(0, i - window)
            end = min(len(sentences), i + window + 1)
            excerpt = " ".join(sentences[start:end])
            matches.append(excerpt)

    return matches


def summarize_topic_with_llm(resume_text, topic, excerpts, api_key):
    """Optional: use an LLM to summarize how strong/relevant the topic is."""
    if not api_key or not excerpts:
        return None

    import openai
    client = openai.OpenAI(api_key=api_key)

    context = "\n".join(f"- {e}" for e in excerpts)
    prompt = f"""Based on these resume excerpts related to "{topic}":
{context}

In 2-3 sentences, summarize how strong this candidate's experience with
"{topic}" appears to be, from an interviewer's perspective."""

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=150,
        temperature=0.3,
    )
    return response.choices[0].message.content


def analyze_topic(resume_text, topic, api_key=None):
    """Main entry point for the topic analysis feature."""
    excerpts = find_relevant_excerpts(resume_text, topic)
    if not excerpts:
        return {
            "found": False,
            "excerpts": [],
            "summary": f"No mention of '{topic}' found in the resume.",
        }

    summary = summarize_topic_with_llm(resume_text, topic, excerpts, api_key)
    return {
        "found": True,
        "excerpts": excerpts,
        "summary": summary,
    }
