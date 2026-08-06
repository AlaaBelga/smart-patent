"""
Capgemini Universal Patent Filter — Streamlit Application
=========================================================
Main entry point for the Streamlit UI. Handles file uploads,
displays extracted metadata and classes, and generates the final
Word report.
"""

import os
import io
import tempfile
import streamlit as st
from docx import Document
from docx.shared import Inches
from docx.text.run import Font, Run
from docxtpl import DocxTemplate, InlineImage, RichText

import importlib
import classification
import extraction
import report
import database

importlib.reload(classification)
importlib.reload(extraction)
importlib.reload(report)
importlib.reload(database)

from classification import lookup_ipc_description
from extraction import extract_word_data, extract_pptx_data, extract_pdf_data, extract_similar_patent_data
from report import append_similar_patents_to_report
from database import save_to_local_database

# --- Streamlit Web Interface ---
st.set_page_config(page_title="Capgemini Universal Patent Filter", layout="wide")
st.title("⚙️ Système de Filtrage Automatique Multi-Formats (DOCX / PPTX / PDF)")

searcher_input = st.text_input("👤 Opérateur / Chercheur connecté :", value="bahae mabrouk")
st.write("---")

# File Uploaders supporting Main Declaration & Optional Similar Patents
uploaded_file = st.file_uploader(
    "Uploader la déclaration d'invention obligatoire (.docx, .pptx ou .pdf)",
    type=["docx", "pptx", "pdf"]
)
similar_patent_files = st.file_uploader(
    "Uploader des brevets similaires optionnels (0 à 50 fichiers .docx, .pptx ou .pdf)",
    type=["docx", "pptx", "pdf"],
    accept_multiple_files=True,
)

if uploaded_file is not None:
    if len(similar_patent_files) > 50:
        st.error("Vous pouvez uploader au maximum 50 brevets similaires.")
        st.stop()

    file_ext = uploaded_file.name.split(".")[-1].lower()
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_path = tmp.name

    try:
        # Dynamically route by file extension
        if file_ext == "docx":
            from docx import Document
            doc = Document(temp_path)
            extracted_data = extract_word_data(doc, uploaded_file)
        elif file_ext == "pptx":
            extracted_data = extract_pptx_data(temp_path, uploaded_file)
        elif file_ext == "pdf":
            extracted_data = extract_pdf_data(temp_path, uploaded_file)
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

    extracted_data["searcher"] = searcher_input

    # Parse primary suggested classes
    classes_str = extracted_data.get("classes", "")
    if classes_str:
        classes_list = [c.strip() for c in classes_str.split(",") if c.strip()]
        domain_descriptions = []
        for cls in classes_list:
            desc = lookup_ipc_description(cls)
            if desc:
                domain_descriptions.append(f"{cls}  : {desc}")
            else:
                domain_descriptions.append(f"{cls}  : ")
        extracted_data["domain"] = "\n".join(domain_descriptions)
    else:
        extracted_data["domain"] = "Non spécifié"

    # Extract similar patents structure + Groq Reformulation
    similar_patents = []
    if similar_patent_files:
        with st.spinner("Extraction et reformulation des abstracts des brevets similaires..."):
            for similar_file in similar_patent_files:
                similar_patents.append(extract_similar_patent_data(similar_file))
        extracted_data["similar_patents"] = similar_patents

    st.success(f"🎉 Fichier {file_ext.upper()} traité avec succès !")

    # View parsed payload JSON excluding the raw bytes context and local tfidf
    display_data = {
        k: v for k, v in extracted_data.items()
        if k not in ["image_bytes", "image_ext", "local_tfidf_classes", "similar_patents"]
    }
    st.json(display_data)

    # Comparison panel for Engine 2 (Local TF-IDF)
    local_tfidf_classes = extracted_data.get("local_tfidf_classes", [])
    if local_tfidf_classes and local_tfidf_classes != [""]:
        with st.expander("🔍 Comparaison — Résultats du moteur TF-IDF local"):
            st.write("Résultats générés de manière **100% locale** et instantanée à partir de la définition de 80k classes WIPO :")
            for cls in local_tfidf_classes:
                desc = lookup_ipc_description(cls)
                st.markdown(f"- **{cls}** — {desc}")

    # Optional image display
    if extracted_data.get("image_bytes"):
        st.subheader("🖼️ Première Figure technique extraite :")
        st.image(extracted_data["image_bytes"], use_container_width=True)

    if similar_patents:
        st.subheader("Brevets similaires ajoutés au rapport")
        for patent in similar_patents:
            with st.expander(f"Publication number: {patent['publication_number']}"):
                st.write(patent["reformulated_abstract"])

    col1, col2 = st.columns(2)
    with col1:
        if st.button("💾 Enregistrer dans la base SQLite", use_container_width=True):
            try:
                save_to_local_database(extracted_data)
                st.success("Données synchronisées dans patents.db !")
            except Exception as e:
                st.error(f"Erreur SQLite : {e}")

    with col2:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        template_path = os.path.join(BASE_DIR, "template.docx")

        if os.path.exists(template_path):
            try:
                doc_tpl = DocxTemplate(template_path)

                context = {
                    "id": extracted_data["id"],
                    "title": extracted_data["title"],
                    "inventors": extracted_data["inventors"],
                    "searcher": extracted_data["searcher"],
                    "summary": RichText(extracted_data["summary"]) if extracted_data.get("summary") else "",
                    "domain": RichText(extracted_data.get("domain", "")) if extracted_data.get("domain") else "",
                    "classes": extracted_data.get("classes", "")
                }

                if extracted_data.get("image_bytes"):
                    image_stream = io.BytesIO(extracted_data["image_bytes"])
                    context["patent_image"] = InlineImage(doc_tpl, image_stream, width=Inches(5.5))
                else:
                    context["patent_image"] = "[Aucune image disponible]"

                doc_tpl.render(context)

                bio = io.BytesIO()
                doc_tpl.save(bio)
                document_bytes = bio.getvalue()

                # Append reconstructed similar patents data to the report output
                document_bytes = append_similar_patents_to_report(document_bytes, similar_patents)

                output_filename = f"Search_Report_{extracted_data['id']}.docx"

                st.download_button(
                    label="📥 Télécharger le document Word généré",
                    data=document_bytes,
                    file_name=output_filename,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Erreur d'exportation Word : {e}")
        else:
            st.error("⚠️ Fichier 'template.docx' introuvable.")
