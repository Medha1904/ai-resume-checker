

import io
import re
from PyPDF2 import PdfReader
from docx import Document


def extract_text_from_pdf(file_bytes):
    """Extract text from a PDF file (bytes)."""
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def extract_text_from_docx(file_bytes):
    """Extract text from a DOCX file (bytes)."""
    doc = Document(io.BytesIO(file_bytes))
    text = "\n".join(para.text for para in doc.paragraphs)
    return text


def extract_text_from_txt(file_bytes):
    """Extract text from a plain text file (bytes)."""
    return file_bytes.decode("utf-8", errors="ignore")


def extract_resume_text(file_bytes, filename):
    """
    Router function: picks the right extractor based on file extension.
    This is the single entry point the rest of the app should call.
    """
    filename_lower = filename.lower()

    if filename_lower.endswith(".pdf"):
        raw_text = extract_text_from_pdf(file_bytes)
    elif filename_lower.endswith(".docx"):
        raw_text = extract_text_from_docx(file_bytes)
    elif filename_lower.endswith(".txt"):
        raw_text = extract_text_from_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {filename}")

    return clean_text(raw_text)


def clean_text(text):
    """Basic cleanup: collapse whitespace, remove weird control characters."""
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def split_into_sections(text):
    """
    Naively splits resume text into likely sections based on common headers.
    Used by the ATS scorer to check which sections are present.
    """
    section_keywords = [
        "summary", "objective", "skills", "experience", "work experience",
        "projects", "education", "certifications", "achievements"
    ]
    found_sections = {}
    text_lower = text.lower()
    for keyword in section_keywords:
        found_sections[keyword] = keyword in text_lower
    return found_sections
