

import streamlit as st
from resume_parser import extract_resume_text
from ats_scorer import compute_ats_score
from topic_analyzer import analyze_topic
from rag_engine import get_top_questions
from resume_comparator import rank_candidates
from weak_verbs import get_verb_report
from knowledge_assistant import ask_knowledge_assistant
from prep_roadmap import generate_prep_roadmap
from role_requirements import ROLE_REQUIREMENTS, role_to_pseudo_jd

st.set_page_config(page_title="AI Knowledge Assistant", layout="wide")

st.title("AI Knowledge Assistant Platform")
st.caption("Resume analysis + RAG-based interview question generator")

# --- Sidebar: mode + API key ---
mode = st.sidebar.radio("Choose mode", ["Candidate", "Interviewer"])
api_key = st.sidebar.text_input(
    "OpenAI API key (optional)",
    type="password",
    help="Without a key, the app still works using TF-IDF retrieval. "
         "With a key, questions get personalized using an LLM.",
)
st.sidebar.divider()
jd_input_mode = st.sidebar.radio("How to specify the target role?", ["Paste full JD", "Select predefined role"])

if jd_input_mode == "Select predefined role":
    selected_role = st.sidebar.selectbox("Role", list(ROLE_REQUIREMENTS.keys()))
    job_description = role_to_pseudo_jd(selected_role)
    with st.sidebar.expander("Preview generated JD"):
        st.write(job_description)
else:
    job_description = st.sidebar.text_area(
        "Job Description",
        help="Used across ATS scoring, question generation, and candidate comparison. "
             "Without it, ATS score and questions are based on general criteria, not a specific role.",
    )

if not job_description.strip():
    st.sidebar.warning("No JD provided — scoring/questions will be generic, not role-specific.")

if mode == "Candidate":
    st.subheader("Candidate Mode: Check your own resume")
else:
    st.subheader("Interviewer Mode: Analyze a candidate's resume")

uploaded_file = st.file_uploader("Upload resume (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"])

if uploaded_file is not None:
    file_bytes = uploaded_file.read()
    resume_text = extract_resume_text(file_bytes, uploaded_file.name)
    st.session_state["resume_text"] = resume_text
    st.success(f"Resume parsed successfully ({len(resume_text.split())} words extracted).")

if "resume_text" in st.session_state:
    resume_text = st.session_state["resume_text"]

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        ["ATS Score", "Topic Analysis", "Top Interview Questions", "Weak Verbs", "Knowledge Assistant", "Prep Roadmap"]
    )

    # --- TAB 1: ATS SCORE ---
    with tab1:
        st.write("### ATS Score")
        st.caption(f"Using job description from sidebar: {'set' if job_description.strip() else 'not set (generic scoring)'}")
        use_semantic = st.checkbox(
            "Use semantic matching (embeddings)",
            value=False,
            help="Requires an API key. Matches meaning, not just exact keywords "
                 "e.g. 'programming in Python' will match a JD keyword 'Python developer'.",
        )
        if st.button("Calculate ATS Score"):
            result = compute_ats_score(
                resume_text, job_description, api_key=api_key if api_key else None, use_semantic=use_semantic
            )
            st.metric("Overall ATS Score", f"{result['total_score']} / 100")

            col1, col2, col3 = st.columns(3)
            col1.metric("Sections", f"{result['section_score']} / 30")
            col2.metric("Keywords", f"{result['keyword_score']} / 40")
            col3.metric("Formatting", f"{result['format_score']} / 30")

            if result["used_semantic_matching"]:
                st.caption("Keyword score computed using semantic embeddings, not exact string match.")

            if result["missing_sections"]:
                st.warning(f"Missing sections: {', '.join(result['missing_sections'])}")
            if result["format_notes"]:
                for note in result["format_notes"]:
                    st.info(note)
            if result["matched_keywords"]:
                st.write(f"Matched {len(result['matched_keywords'])} of {result['total_keywords_checked']} keywords checked.")

            if mode == "Candidate":
                st.write("### 💡 How to improve your score")
                for suggestion in result["suggestions"]:
                    st.write(f"- {suggestion}")
            else:
                hv = result["hiring_view"]
                st.write("### 🎯 Hiring Recommendation")
                st.write(f"**{hv['recommendation']}**")

                col_a, col_b = st.columns(2)
                with col_a:
                    st.write("**✅ Reasons to consider hiring:**")
                    if hv["strengths"]:
                        for s in hv["strengths"]:
                            st.write(f"- {s}")
                    else:
                        st.write("- No strong positive signals found.")
                with col_b:
                    st.write("**⚠️ Reasons for caution / rejection:**")
                    if hv["concerns"]:
                        for c in hv["concerns"]:
                            st.write(f"- {c}")
                    else:
                        st.write("- No significant concerns found.")

            if result["explanation"]:
                st.write("**AI-generated explanation (deeper analysis):**")
                st.write(result["explanation"])

    # --- TAB 2: TOPIC ANALYSIS ---
    with tab2:
        st.write("### Ask about any topic/skill")
        topic = st.text_input("e.g. Python, SQL, leadership, machine learning")
        if st.button("Analyze Topic") and topic:
            result = analyze_topic(resume_text, topic, api_key if api_key else None)
            if result["found"]:
                st.write("**Relevant excerpts from resume:**")
                for e in result["excerpts"]:
                    st.write(f"- {e}")
                if result["summary"]:
                    st.write("**AI Summary:**")
                    st.write(result["summary"])
            else:
                st.warning(result["summary"])

    # --- TAB 3: RAG QUESTION ENGINE ---
    with tab3:
        st.write("### Top 10 Likely Interview Questions")
        st.caption(
            "Retrieval: TF-IDF similarity against a curated question bank. "
            "Generation: personalized with an LLM if an API key is provided."
        )
        st.caption(f"Using job description from sidebar: {'set' if job_description.strip() else 'not set (generic questions)'}")
        if st.button("Generate Questions"):
            with st.spinner("Retrieving and generating questions..."):
                questions, retrieved = get_top_questions(
                    resume_text,
                    api_key=api_key if api_key else None,
                    job_description=job_description if job_description.strip() else None,
                )
            for q in questions[:10]:
                st.write(q)

            with st.expander("See raw retrieved questions (before personalization)"):
                for r in retrieved:
                    st.write(f"[{r['tag']}] {r['question']}")

    # --- TAB 4: WEAK ACTION VERBS ---
    with tab4:
        st.write("### Weak Action Verb Detector")
        st.caption("Rule-based check — no API key needed. Flags vague/passive phrases and suggests stronger alternatives.")
        if st.button("Scan for Weak Verbs"):
            report = get_verb_report(resume_text)
            if report["is_clean"]:
                st.success("No weak/passive verbs detected — resume language looks strong!")
            else:
                st.warning(f"Found {report['total_weak_phrases_found']} weak phrase(s), "
                           f"{report['total_occurrences']} total occurrence(s).")
                for finding in report["findings"]:
                    st.write(
                        f"**\"{finding['weak_phrase']}\"** (found {finding['occurrences']}x) → "
                        f"try: {', '.join(finding['suggested_alternatives'])}"
                    )

    # --- TAB 5: KNOWLEDGE ASSISTANT ---
    with tab5:
        st.write("### Ask the Knowledge Assistant")
        st.caption(
            "Ask anything about resumes, ATS, or role-specific skills — e.g. "
            "\"Is my resume ATS-friendly?\" or \"What skills should a Data Analyst have?\""
        )
        use_own_resume = st.checkbox("Personalize answer using my uploaded resume", value=True)
        question = st.text_input("Your question")
        if st.button("Ask") and question:
            with st.spinner("Retrieving relevant knowledge..."):
                answer, retrieved = ask_knowledge_assistant(
                    question,
                    api_key=api_key if api_key else None,
                    resume_text=resume_text if use_own_resume else None,
                )
            st.write("**Answer:**")
            st.write(answer)
            with st.expander("See retrieved knowledge base entries used"):
                for kb in retrieved:
                    st.write(f"[{kb['topic']}] {kb['content']}")

    # --- TAB 6: PREP ROADMAP (JD-based preparation plan) ---
    with tab6:
        st.write("### Preparation Roadmap for This Role")
        st.caption(
            "Compares your resume against the job description in the sidebar, "
            "then generates a phase-by-phase study plan — what to revise, what to "
            "learn, and how to prepare, like a flowchart you can follow."
        )
        if not job_description.strip():
            st.warning("Add a job description in the sidebar first — the roadmap is built around a specific role.")
        else:
            if st.button("Generate My Prep Roadmap"):
                with st.spinner("Analyzing gaps and building your roadmap..."):
                    roadmap = generate_prep_roadmap(
                        resume_text, job_description, api_key=api_key if api_key else None
                    )

                col_a, col_b = st.columns(2)
                with col_a:
                    st.write("**✅ Already Covered**")
                    if roadmap["strengths"]:
                        for s in roadmap["strengths"]:
                            st.write(f"- {s}")
                    else:
                        st.write("- No clear overlaps found yet.")
                with col_b:
                    st.write("**📌 Needs Preparation**")
                    if roadmap["gaps"]:
                        for g in roadmap["gaps"]:
                            st.write(f"- **{g}**")
                            example = roadmap["example_bullets"].get(g)
                            if example:
                                st.caption(f"  💡 Example bullet: {example}")
                    else:
                        st.write("- No major gaps — great alignment!")

                st.divider()

                if roadmap["llm_plan"]:
                    st.write("### 🗺️ Your Personalized Roadmap")
                    st.write(roadmap["llm_plan"])
                else:
                    st.write("### 🗺️ Your Step-by-Step Roadmap")
                    for phase_name, details in roadmap["rule_based_plan"].items():
                        with st.expander(phase_name, expanded=True):
                            st.caption(details["focus"])
                            for item in details["items"]:
                                st.write(f"- {item}")
else:
    st.info("Upload a resume to get started.")

# --- Interviewer-only feature: compare multiple candidates ---
if mode == "Interviewer":
    st.divider()
    st.subheader("Compare Multiple Candidates")
    st.caption("Upload several resumes and a job description to rank candidates by fit.")

    compare_files = st.file_uploader(
        "Upload multiple resumes", type=["pdf", "docx", "txt"],
        accept_multiple_files=True, key="compare_files"
    )
    st.caption(f"Comparing against job description from sidebar: {'set' if job_description.strip() else 'NOT SET — please add a JD in the sidebar'}")
    use_semantic_compare = st.checkbox(
        "Use semantic ranking (embeddings)", value=False, key="compare_semantic"
    )

    if st.button("Rank Candidates") and compare_files and job_description.strip():
        resumes = {}
        for f in compare_files:
            text = extract_resume_text(f.read(), f.name)
            resumes[f.name] = text

        ranked, method_used = rank_candidates(
            resumes, job_description, api_key=api_key if api_key else None, use_semantic=use_semantic_compare
        )
        st.caption(f"Ranking method used: {method_used.upper()} similarity")
        for i, (name, score) in enumerate(ranked, start=1):
            st.write(f"**#{i} — {name}**: {score}% match")
