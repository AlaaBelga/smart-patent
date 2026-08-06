"""
Report Generation & Groq Integration
=====================================
Helpers for reformulating patent abstracts via the Groq API and for
appending similar-patent sections to the generated Word report.
"""

import os
import io

import requests
import streamlit as st
from docx import Document


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GROQ_ABSTRACT_SYSTEM_PROMPT = (
    "Tu es un ingénieur expert. Lis ce texte technique et rédige un résumé "
    "abstrait de 5 lignes expliquant le fonctionnement global.\n"
    "Règles absolues :\n"
    "1. Commence DIRECTEMENT par le contenu de l'explication sans aucune formule d'introduction "
    "(ne commence pas par : 'Voici le résumé...', 'Ce document présente...', 'Résumé :').\n"
    "2. Tu dois reformuler les concepts avec tes propres mots. Ne copie-colle "
    "aucune phrase du texte original."
)


# ---------------------------------------------------------------------------
# Groq helpers
# ---------------------------------------------------------------------------

def get_groq_api_key():
    """Reads the Groq API key from Streamlit secrets or environment variables."""
    try:
        key = st.secrets.get("GROQ_API_KEY")
        if key:
            return key
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


def reformulate_abstract_with_groq(abstract_text):
    """Sends a similar patent abstract to Groq and returns a five-line reformulation."""
    if not abstract_text or abstract_text.startswith("Abstract non"):
        return "Résumé abstrait non disponible : aucun abstract exploitable n'a été détecté."

    api_key = get_groq_api_key()
    if not api_key:
        return (
            "Résumé abstrait non généré : configurez GROQ_API_KEY "
            "dans Streamlit secrets ou l'environnement."
        )

    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 350,
        "messages": [
            {"role": "system", "content": GROQ_ABSTRACT_SYSTEM_PROMPT},
            {"role": "user", "content": abstract_text[:12000]},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()

        # Remove common introductory sentences that might end with a colon
        lines = content.splitlines()
        if lines:
            first_line = lines[0].strip()
            first_line_lower = first_line.lower()
            intro_prefixes = [
                "voici ", "ce texte ", "ce document ", "le présent ",
                "le present ", "résumé ", "resume ", "l'invention ",
                "linvention ",
            ]
            if any(first_line_lower.startswith(pref) for pref in intro_prefixes):
                if first_line.endswith(":") or len(first_line) < 140:
                    lines = lines[1:]
                    content = "\n".join(lines).strip()

        return content or abstract_text
    except Exception as exc:
        print(f"Groq API Error: {exc}. Falling back to original abstract.")
        return abstract_text


# ---------------------------------------------------------------------------
# Word report helpers
# ---------------------------------------------------------------------------

def append_similar_patents_to_report(document_bytes, similar_patents):
    """Appends similar patent publication numbers, original abstracts, and reformulated abstracts to the DOCX."""
    if not similar_patents:
        return document_bytes

    doc = Document(io.BytesIO(document_bytes))
    doc.add_page_break()
    doc.add_heading("Brevets similaires", level=1)
    
    # 1. Summary section of all similar patent IDs
    p_intro = doc.add_paragraph()
    p_intro.add_run("Brevets similaires analysés :").bold = True
    for patent in similar_patents:
        pub_num = patent.get("publication_number", "Inconnu")
        doc.add_paragraph(f"• {pub_num}")
        
    doc.add_paragraph("")  # Spacing

    # 2. Detailed section for each patent (Reformulated first, then Original)
    for patent in similar_patents:
        pub_num = patent.get("publication_number", "Inconnu")
        doc.add_heading(f"Publication number: {pub_num}", level=2)
        
        # Reformulated Abstract first
        p_ref = doc.add_paragraph()
        p_ref.add_run("Abstract reformulé :\n").bold = True
        p_ref.add_run(patent.get("reformulated_abstract", "Non détecté"))
        
        # Original Abstract second
        p_orig = doc.add_paragraph()
        p_orig.add_run("Abstract original :\n").bold = True
        p_orig.add_run(patent.get("abstract", "Non détecté"))

    output = io.BytesIO()
    doc.save(output)
    return output.getvalue()
