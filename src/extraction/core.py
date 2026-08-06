"""
Patent Data Extraction
======================
Parsers for DOCX, PPTX, and PDF invention declarations.  Each parser
extracts structured patent metadata (ID, title, inventors, summary,
suggested IPC classes, first technical figure).
"""

import os
import re
import io
import tempfile

import pdfplumber
from docx import Document
from pptx import Presentation
from deep_translator import GoogleTranslator

from src.classification.core import fetch_suggested_classes
from src.reporting.core import reformulate_abstract_with_groq


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def extract_english_part(text):
    """Extracts the English section if multi-language markers (EN/FR/etc.) are present."""
    # 1. If it starts with or contains a clear EN marker, extract the capture group
    match = re.search(
        r'(?:(?:^|\b)(?:EN|ENGLISH)\b\s*[:\-]\s*|(?:\b|\s|^)\(EN\)\s*[:\-]?\s*|(?:\b|\s|^)\[EN\]\s*[:\-]?\s*)'
        r'(.+?)'
        r'(?=\b(?:FR|FRENCH|DE|GERMAN|ES|SPANISH|JA|ZH|KO)\b\s*[:\-]\s*|(?:\s|^)\((?:FR|DE|ES|JA|ZH|KO)\)\s*[:\-]?\s*|(?:\s|^)\[(?:FR|DE|ES|JA|ZH|KO)\]\s*[:\-]?\s*|$)',
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if match:
        return match.group(1).strip()

    # 2. Fallback: If no explicit EN header, but contains FR/DE/ES/JA headers, truncate the text before it!
    trunc_match = re.search(
        r'(?=\b(?:FR|FRENCH|DE|GERMAN|ES|SPANISH|JA|ZH|KO)\b\s*[:\-]\s*|(?:\s|^)\((?:FR|DE|ES|JA|ZH|KO)\)\s*[:\-]?\s*|(?:\s|^)\[(?:FR|DE|ES|JA|ZH|KO)\]\s*[:\-]?\s*)',
        text,
        re.IGNORECASE
    )
    if trunc_match:
        return text[:trunc_match.start()].strip()

    return text


def translate_if_needed(text):
    """Ensures the text is in English (extracts English part or translates non-English languages)."""
    if not text.strip():
        return text

    # 1. Extract English part if both EN and other languages are present
    cleaned_text = extract_english_part(text)

    # 2. Check if the remaining text is in French, German, Spanish, or Italian and translate it to English
    try:
        import re
        # Precise non-English word indicators with word boundaries (excluding common English words like 'in' or 'to')
        indicators = r"\b(les|des|dans|sont|pour|avec|cette|qui|que|la|le|du|sur|par|et|der|die|das|und|ist|sind|zu|den|von|mit|fuer|für|eine?|auf|es|nicht|aus|erfindung|zusammenfassung|el|los|las|con|para|por|del|al|se|su|il|gli|rivendicazioni|descrizione|di|da|della|dei|degli|che|non|en|como|un[oa]?|une)\b"
        
        low_text = cleaned_text.lower()
        
        # Check for accents/umlauts or indicator words
        has_accents = re.search(r"[éèàùçâêîôûëïüäößñíóúáìòùÉÈÀÙÇÂÊÎÔÛËÏÜÄÖßÑÍÓÚÁÌÒÙ]", cleaned_text)
        has_indicators = re.search(indicators, low_text)
        
        if has_accents or has_indicators:
            translated = GoogleTranslator(source="auto", target="en").translate(cleaned_text)
            # Prevent returning Google 500 rate limit pages or server errors
            if "server error" in translated.lower() or "500" in translated or "<html" in translated.lower():
                return cleaned_text
            return translated
    except Exception:
        pass

    return cleaned_text


def matches_date_trigger(text):
    """Checks if text contains date of invention metadata triggers robustly."""
    low = text.lower()
    if "date" in low and ("invention" in low or "inven" in low):
        return True
    if "date" in low and ("creation" in low or "crea" in low):
        return True
    if "data" in low and "invenz" in low:
        return True
    if "datum" in low:
        return True
    if "fecha" in low and "invenc" in low:
        return True
    return False


def matches_legal_trigger(text):
    """Checks if text contains legal acceptance metadata triggers robustly."""
    low = text.lower()
    if "process" in low and ("accept" in low or "implies" in low):
        return True
    if "processus" in low and "accept" in low:
        return True
    if "accettazione" in low or "akzeptiert" in low or "aceptaci" in low or "fortführung" in low or "fortfuehrung" in low:
        return True
    return False



# ---------------------------------------------------------------------------
# Generic text extraction
# ---------------------------------------------------------------------------

def extract_text_from_uploaded_file(temp_path, file_ext):
    """Extracts plain text from a DOCX, PPTX, or PDF upload."""
    if file_ext == "docx":
        doc = Document(temp_path)
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        parts.append(cell_text)
        return "\n".join(parts)

    if file_ext == "pptx":
        prs = Presentation(temp_path)
        parts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    text = shape.text.strip()
                    if text:
                        parts.append(text)
        return "\n".join(parts)

    if file_ext == "pdf":
        parts = []
        with pdfplumber.open(temp_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    parts.append(text)
        return "\n".join(parts)

    return ""


# ---------------------------------------------------------------------------
# Publication number extraction
# ---------------------------------------------------------------------------

def extract_publication_number(text, fallback_name):
    """Finds the strongest publication number candidate in patent text."""
    label_pattern = re.compile(
        r"(?:publication\s*(?:number|no\.?|num(?:ber)?\.?)|pub\.?\s*no\.?|"
        r"num[ée]ro\s+de\s+publication)\s*[:\-]?\s*"
        r"([A-Z]{2}\s*\d{4,13}\s*[A-Z]?\d?)",
        re.IGNORECASE,
    )
    match = label_pattern.search(text)
    if match:
        return re.sub(r"\s+", "", match.group(1)).upper()

    patent_pattern = re.compile(r"\b([A-Z]{2}\s*\d{6,13}\s*[A-Z]\d?)\b")
    match = patent_pattern.search(text)
    if match:
        return re.sub(r"\s+", "", match.group(1)).upper()

    name_match = patent_pattern.search(fallback_name)
    if name_match:
        return re.sub(r"\s+", "", name_match.group(1)).upper()

    return os.path.splitext(fallback_name)[0]


# ---------------------------------------------------------------------------
# Abstract extraction
# ---------------------------------------------------------------------------

def extract_abstract_from_text(text):
    """Extracts the abstract block from patent text."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    abstract_headings = {
        "abstract", "abrégé", "abrege", "résumé", "resume", "resumen",
        "riassunto", "zusammenfassung",
    }
    stop_headings = [
        "claims", "claim", "revendications", "description", "background",
        "technical field", "field of the invention", "drawings", "figures",
        "detailed description", "summary of invention",
        "summary of the invention",
        # German
        "patentansprüche", "patentansprueche", "ansprüche", "ansprueche",
        "beschreibung", "hintergrund", "stand der technik", "zeichnungen",
        "figuren", "abbildungen",
        # Spanish
        "reivindicaciones", "descripción", "descripcion", "antecedentes",
        "estado de la técnica", "estado de la tecnica", "dibujos",
        # Italian
        "rivendicazioni", "descrizione", "sfondo", "stato della tecnica",
        "disegni",
    ]
    metadata_indicators = [
        "international search report",
        "designated states",
        "received at international bureau",
        "international report on patentability",
        "european patent office",
        "african intellectual property organization",
        "african regional",
        "eurasian patent organization",
        "pct:",
        "iprp",
        "designated office",
        "designated countries",
        "national phase",
        "form pct/",
        "date of mailing",
        "authorized officer",
        "patent cooperation treaty",
    ]

    capture = False
    collected = []
    for line in lines:
        low = line.lower().strip(": ")
        if not capture and low in abstract_headings:
            capture = True
            remainder = re.sub(
                r"^\s*abstract\s*[:\-]?\s*", "", line, flags=re.IGNORECASE
            ).strip()
            if remainder and remainder.lower() != "abstract":
                collected.append(remainder)
            continue

        if capture:
            if (
                any(heading in low for heading in stop_headings)
                or any(indicator in low for indicator in metadata_indicators)
                or re.search(r"\b[A-Z]{2}(?:\s*,\s*[A-Z]{2}){5,}", line)
            ):
                break
            collected.append(line)

    if not collected:
        inline_match = re.search(
            r"\babstract\b\s*[:\-]?\s*(.+?)"
            r"(?=\n\s*(?:claims?|description|background|technical field)\b|$)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if inline_match:
            collected = [inline_match.group(1).strip()]

    abstract = re.sub(r"\s+", " ", "\n".join(collected)).strip()

    # Clean/truncate metadata if present in the final abstract text
    if abstract and abstract != "Abstract non détecté":
        low_abstract = abstract.lower()
        earliest_idx = -1

        for indicator in metadata_indicators:
            idx = low_abstract.find(indicator)
            if idx != -1:
                if earliest_idx == -1 or idx < earliest_idx:
                    earliest_idx = idx

        # Check for designated countries list pattern (e.g. "AE, AG, AL, AM...")
        regex_match = re.search(
            r"\b[A-Z]{2}(?:\s*,\s*[A-Z]{2}){5,}", abstract
        )
        if regex_match:
            idx = regex_match.start()
            if earliest_idx == -1 or idx < earliest_idx:
                earliest_idx = idx

        if earliest_idx != -1:
            abstract = abstract[:earliest_idx].rstrip(" :-.,")

    if abstract and abstract != "Abstract non détecté":
        return translate_if_needed(abstract)
    return "Abstract non détecté"


# ---------------------------------------------------------------------------
# Similar patent extraction
# ---------------------------------------------------------------------------

def extract_similar_patent_data(uploaded_file):
    """Extracts publication number and reformulated abstract for one similar patent."""
    file_ext = uploaded_file.name.split(".")[-1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_path = tmp.name

    try:
        text = extract_text_from_uploaded_file(temp_path, file_ext)
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

    raw_abstract = extract_abstract_from_text(text)
    abstract = translate_if_needed(raw_abstract)
    return {
        "file_name": uploaded_file.name,
        "publication_number": extract_publication_number(text, uploaded_file.name),
        "abstract": abstract,
        "reformulated_abstract": reformulate_abstract_with_groq(abstract),
    }


# ---------------------------------------------------------------------------
# Format-specific extraction parsers
# ---------------------------------------------------------------------------

def extract_word_data(doc, uploaded_file):
    """Moteur d'extraction pour les fichiers Word (.docx)"""
    original_name = uploaded_file.name
    if "-Invention" in original_name:
        patent_id = original_name.split("-Invention")[0].strip()
    else:
        id_match = re.search(r'([a-zA-Z0-9]+)', original_name)
        patent_id = id_match.group(1) if id_match else "Inconnu"

    inventors = []
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            for idx, c in enumerate(cells):
                c_lower = c.lower()
                if len(c_lower) < 30 and (
                    any(keyword in c_lower for keyword in [
                        "nom, pr", "name, vor", "apellidos, nom",
                        "cognome, nom", "name, first", "surname",
                    ]) or
                    c_lower in [
                        "nom", "name", "apellidos", "cognome",
                        "inventeur", "erfinder", "inventore", "inventor",
                    ]
                ):
                    if idx + 1 < len(cells):
                        name = cells[idx + 1].split("\n")[0].strip()
                        if name and name not in inventors:
                            inventors.append(name)
                        break
    inventors_str = ", ".join(inventors)

    title = "Titre non détecté"
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    for idx, txt in enumerate(paragraphs):
        if matches_legal_trigger(txt):
            if idx + 1 < len(paragraphs):
                title = paragraphs[idx + 1]
            break
        if matches_date_trigger(txt):
            if idx - 1 >= 0:
                title = paragraphs[idx - 1]
            break

    summary_lines = []
    capture = False
    start_signals = [
        "quelques mots", "few words", "pocas palabras",
        "poche parole", "wenigen worten", "kurz gesagt",
    ]
    stop_signals = [
        "résumé de l’invention", "résumé de l'invention",
        "summary of the invention", "invention summary",
        "summary of invention", "resumen de la invención",
        "resumen de la invencion", "riassunto dell'invenzione",
        "riepilogo dell'invenzione", "zusammenfassung der erfindung",
        "1 – ", "1 - ", "technologies",
    ]

    ignore_list = [
        "donner les", "5 lignes", "veuillez", "describe las",
        "describe the", "descrivere le", "descrivi le", "descrivi",
        "beschreiben sie", "indicate the", "indiquer", "indicar",
        "indicare", "5 lines", "5 líne", "5 zeil", "5 righ",
        "maximaal", "maximum 5", "max 5", "máximo 5", "massimo 5",
        "maximal 5", "características", "caratteristiche",
        "wesentlichen merkmale",
    ]

    for p in doc.paragraphs:
        txt = p.text.strip()
        if not capture:
            if any(signal in txt.lower() for signal in start_signals):
                capture = True
                continue
        if capture and any(signal in txt.lower() for signal in stop_signals):
            capture = False
            break
        if capture:
            if any(ignore in txt.lower() for ignore in ignore_list):
                continue
            summary_lines.append(txt)

    summary_str = "\n".join([line for line in summary_lines if line])
    if not summary_str:
        full_text = "\n".join(
            [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        )
        abstract_fallback = extract_abstract_from_text(full_text)
        if abstract_fallback and abstract_fallback != "Abstract non détecté":
            summary_str = abstract_fallback

    image_bytes = None
    image_ext = "png"
    try:
        desc_started = False
        desc_keywords = [
            "description détaillée", "description detaillee", "détail",
            "detail", "detailed description",
            "detaillierte beschreibung",
            "descripción détaillée", "descripcion detallada",
            "descrizione dettagliata",
        ]

        target_rId = None
        for p in doc.paragraphs:
            text = p.text.strip()
            if not desc_started:
                if any(kw in text.lower() for kw in desc_keywords):
                    desc_started = True

            if desc_started:
                xml_str = p._p.xml
                match = re.search(r'r:embed="([^"]+)"', xml_str)
                if match:
                    rId = match.group(1)
                    if rId in doc.part.rels:
                        rel = doc.part.rels[rId]
                        ext = rel.target_part.content_type.split("/")[-1].lower()
                        if "svg" not in ext and "svg" not in rel.target_ref.lower():
                            target_rId = rId
                            break

        if target_rId and target_rId in doc.part.rels:
            rel = doc.part.rels[target_rId]
            image_bytes = rel.target_part.blob
            image_ext = rel.target_part.content_type.split("/")[-1].lower()
        else:
            image_counter = 0
            for rel_id, rel in doc.part.rels.items():
                if "image" in rel.target_ref:
                    ext = rel.target_part.content_type.split("/")[-1].lower()
                    if "svg" in ext or "svg" in rel.target_ref.lower():
                        continue
                    image_counter += 1
                    if image_counter == 2:
                        image_bytes = rel.target_part.blob
                        image_ext = ext
                        break

            if image_bytes is None and image_counter == 1:
                for rel_id, rel in doc.part.rels.items():
                    if "image" in rel.target_ref:
                        ext = rel.target_part.content_type.split("/")[-1].lower()
                        if "svg" in ext or "svg" in rel.target_ref.lower():
                            continue
                        image_bytes = rel.target_part.blob
                        image_ext = ext
                        break
    except Exception:
        pass

    final_summary = translate_if_needed(summary_str)
    classes, local_tfidf_classes = fetch_suggested_classes(final_summary)
    classes_str = ", ".join(classes)

    return {
        "id": patent_id,
        "title": translate_if_needed(title),
        "inventors": inventors_str if inventors_str else "Non détectés",
        "summary": final_summary,
        "classes": classes_str,
        "local_tfidf_classes": local_tfidf_classes,
        "image_bytes": image_bytes,
        "image_ext": image_ext,
    }


def extract_pptx_data(temp_path, uploaded_file):
    """Moteur d'extraction pour les présentations PowerPoint (.pptx)"""
    prs = Presentation(temp_path)

    original_name = uploaded_file.name
    id_match = re.search(r'([a-zA-Z0-9_\-]+)', original_name)
    patent_id = id_match.group(1).split("-")[0].strip() if id_match else "Inconnu"

    slide1_text = []
    for shape in prs.slides[0].shapes:
        if shape.has_text_frame:
            for paragraph in shape.text_frame.paragraphs:
                txt = paragraph.text.strip()
                if txt:
                    slide1_text.append(txt)

    title = slide1_text[0] if len(slide1_text) > 0 else "Titre non détecté"
    inventors_list = []
    for txt in slide1_text[1:]:
        if not re.search(r"\d{2}-\d{2}-\d{4}", txt) and len(txt) < 50:
            inventors_list.append(txt)
    inventors_str = ", ".join(inventors_list) if inventors_list else "Non détectés"

    summary_lines = []
    capture = False
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    txt = paragraph.text.strip()
                    if (
                        "invention description" in txt.lower()
                        or "description de l'invention" in txt.lower()
                    ):
                        capture = True
                        if "–" in txt:
                            summary_lines.append(txt.split("–")[1].strip())
                        continue
                    if capture and (
                        "5.2" in txt
                        or "problem" in txt.lower()
                        or "problème" in txt.lower()
                    ):
                        capture = False
                        break
                    if capture and txt:
                        if not txt.startswith("Figure"):
                            summary_lines.append(txt)
        if not capture and summary_lines:
            break
    summary_str = "\n".join(summary_lines) if summary_lines else "Résumé non trouvé"

    image_bytes, image_ext, found_image = None, "png", False
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.shape_type == 13:  # 13 = PICTURE
                image_bytes = shape.image.blob
                image_ext = shape.image.ext
                found_image = True
                break
        if found_image:
            break

    final_summary = translate_if_needed(summary_str)
    classes, local_tfidf_classes = fetch_suggested_classes(final_summary)
    classes_str = ", ".join(classes)

    return {
        "id": patent_id,
        "title": translate_if_needed(title),
        "inventors": inventors_str,
        "summary": final_summary,
        "classes": classes_str,
        "local_tfidf_classes": local_tfidf_classes,
        "image_bytes": image_bytes,
        "image_ext": image_ext,
    }


def extract_pdf_data(temp_path, uploaded_file):
    """Moteur d'extraction robuste pour les fichiers PDF (.pdf)"""
    original_name = uploaded_file.name
    id_match = re.search(r'([a-zA-Z0-9_\-]+)', original_name)
    patent_id = id_match.group(1).split("-")[0].strip() if id_match else "Inconnu"

    title = "Titre non détecté"
    inventors_list = []
    summary_lines = []

    with pdfplumber.open(temp_path) as pdf:
        meta_page = None
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                lines = [line.strip() for line in text.split("\n") if line.strip()]
                if any(matches_date_trigger(line) for line in lines):
                    meta_page = page
                    break

        if meta_page is not None:
            text_lines = [
                line.strip()
                for line in meta_page.extract_text().split("\n")
                if line.strip()
            ]
            for idx, line in enumerate(text_lines):
                if matches_date_trigger(line):
                    if idx - 1 >= 0:
                        title = text_lines[idx - 1]
                    break
        else:
            first_page_text = pdf.pages[0].extract_text()
            if first_page_text:
                text_lines = [
                    line.strip()
                    for line in first_page_text.split("\n")
                    if line.strip()
                ]
                if text_lines:
                    title = text_lines[0]

        # 1. Look for inventors in tables (only check the first page to prevent table extraction hang on large PDFs)
        if pdf.pages:
            tables = pdf.pages[0].extract_tables()
            for t in tables:
                for row in t:
                    cells = [
                        str(cell).strip() for cell in row if cell is not None
                    ]
                    for idx, c in enumerate(cells):
                        c_lower = c.lower()
                        if len(c_lower) < 30 and (
                            any(keyword in c_lower for keyword in [
                                "nom, pr", "name, vor", "apellidos, nom",
                                "cognome, nom", "name, first", "surname",
                            ]) or
                            c_lower in [
                                "nom", "name", "apellidos", "cognome",
                                "inventeur", "erfinder", "inventore",
                                "inventor",
                            ]
                        ):
                            if idx + 1 < len(cells):
                                name = cells[idx + 1].split("\n")[0].strip()
                                if name and name not in inventors_list:
                                    inventors_list.append(name)
                                break

        # 2. Look for plain text inventor list (e.g., WIPO forms - only check first page or meta_page)
        pages_to_check = [meta_page] if meta_page is not None else ([pdf.pages[0]] if pdf.pages else [])
        for page in pages_to_check:
            text = page.extract_text()
            if text:
                text_lines = text.split('\n')
                capture_inventors = False
                for line in text_lines:
                    low_line = line.lower().strip()
                    
                    # Stop if we hit another section marker
                    if capture_inventors and (re.match(r'^\(\d{2}\)', low_line) or "agent(" in low_line or "title (" in low_line or "titre (" in low_line or "abstract:" in low_line):
                        capture_inventors = False
                        
                    if not capture_inventors and ("(72) inventor" in low_line or "inventeur(s)" in low_line or "inventor(s):" in low_line or "inventeurs :" in low_line):
                        capture_inventors = True
                        if ":" in line:
                            parts = line.split(":", 1)[1].strip()
                            if parts:
                                # Inventors are often separated by semicolons from their addresses
                                name_part = parts.split(";")[0].strip()
                                if name_part and name_part not in inventors_list:
                                    inventors_list.append(name_part)
                        continue
                        
                    if capture_inventors:
                        if not line.strip():
                            continue
                        name_part = line.split(";")[0].strip()
                        if name_part and len(name_part) < 50:
                            if name_part not in inventors_list:
                                inventors_list.append(name_part)

        capture = False
        start_signals = [
            "quelques mots", "few words", "pocas palabras",
            "poche parole", "wenigen worten", "kurz gesagt",
            "invention description", "description de l'invention",
        ]
        stop_signals = [
            "résumé de l'invention", "résumé de l'invention",
            "summary of the invention", "invention summary",
            "summary of invention", "resumen de la invención",
            "resumen de la invencion", "riassunto dell'invenzione",
            "riepilogo dell'invenzione",
            "zusammenfassung der erfindung",
            "1 – ", "1 - ", "technologies", "5.2", "problem",
            "problème", "zusammenfassung",
        ]

        ignore_list = [
            "donner les", "5 lignes", "veuillez", "describe las",
            "describe the", "descrivere le", "descrivi le", "descrivi",
            "beschreiben sie", "indicate the", "indiquer", "indicar",
            "indicare", "5 lines", "5 líne", "5 zeil", "5 righ",
            "maximaal", "maximum 5", "max 5", "máximo 5", "massimo 5",
            "maximal 5", "características", "caratteristiche",
            "wesentlichen merkmale",
        ]

        for page in pdf.pages:
            page_text = page.extract_text()
            if not page_text:
                continue

            for line in page_text.split("\n"):
                txt = line.strip()
                if not txt:
                    continue

                if not capture:
                    if any(
                        signal in txt.lower() for signal in start_signals
                    ):
                        capture = True
                        if "–" in txt:
                            summary_lines.append(txt.split("–")[1].strip())
                        continue

                if capture and any(
                    signal in txt.lower() for signal in stop_signals
                ):
                    capture = False
                    break

                if capture:
                    if not txt.startswith("Figure") and not any(
                        ignore in txt.lower() for ignore in ignore_list
                    ):
                        summary_lines.append(txt)

            if not capture and summary_lines:
                break

        image_bytes = None
        image_ext = "png"
        try:
            desc_page_idx = None
            desc_keywords = [
                "description détaillée", "description detaillee",
                "détail", "detail", "detailed description",
                "detaillierte beschreibung",
                "descripción detallada", "descripcion detallada",
                "descrizione dettagliata",
            ]
            for idx, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and any(kw in text.lower() for kw in desc_keywords):
                    desc_page_idx = idx
                    break

            start_page_idx = (
                desc_page_idx if desc_page_idx is not None else 0
            )

            selected_img = None
            selected_page = None
            first_skipped_img = None
            first_skipped_page = None

            for i in range(start_page_idx, len(pdf.pages)):
                page = pdf.pages[i]
                page_candidates = []
                for j, img_obj in enumerate(page.images):
                    if i == 0 and j == 0:
                        first_skipped_img = img_obj
                        first_skipped_page = page
                        continue

                    w = img_obj["x1"] - img_obj["x0"]
                    h = img_obj["bottom"] - img_obj["top"]
                    area = w * h
                    page_candidates.append((area, img_obj, page))

                if page_candidates:
                    page_candidates.sort(key=lambda x: x[0], reverse=True)
                    selected_img = page_candidates[0][1]
                    selected_page = page_candidates[0][2]
                    break

            if selected_img is None:
                global_candidates = []
                for i, page in enumerate(pdf.pages):
                    for j, img_obj in enumerate(page.images):
                        if i == 0 and j == 0:
                            first_skipped_img = img_obj
                            first_skipped_page = page
                            continue
                        w = img_obj["x1"] - img_obj["x0"]
                        h = img_obj["bottom"] - img_obj["top"]
                        area = w * h
                        global_candidates.append((area, img_obj, page))

                if global_candidates:
                    global_candidates.sort(
                        key=lambda x: x[0], reverse=True
                    )
                    selected_img = global_candidates[0][1]
                    selected_page = global_candidates[0][2]
                elif first_skipped_img is not None:
                    selected_img = first_skipped_img
                    selected_page = first_skipped_page

            if selected_img is not None:
                x0 = selected_img["x0"]
                top = selected_img["top"]
                x1 = selected_img["x1"]
                bottom = selected_img["bottom"]

                threshold = 50
                all_objs = []
                for r in selected_page.rects:
                    all_objs.append(
                        (r["x0"], r["top"], r["x1"], r["bottom"])
                    )
                for l_obj in selected_page.lines:
                    all_objs.append(
                        (l_obj["x0"], l_obj["top"], l_obj["x1"], l_obj["bottom"])
                    )
                for c in selected_page.curves:
                    all_objs.append(
                        (c["x0"], c["top"], c["x1"], c["bottom"])
                    )
                for im in selected_page.images:
                    all_objs.append(
                        (im["x0"], im["top"], im["x1"], im["bottom"])
                    )

                changed = True
                while changed:
                    changed = False
                    to_remove = []
                    for obj in all_objs:
                        o_x0, o_top, o_x1, o_bottom = (
                            obj[0], obj[1], obj[2], obj[3],
                        )

                        expanded_x0 = x0 - threshold
                        expanded_top = top - threshold
                        expanded_x1 = x1 + threshold
                        expanded_bottom = bottom + threshold

                        if not (
                            o_x1 < expanded_x0
                            or o_x0 > expanded_x1
                            or o_bottom < expanded_top
                            or o_top > expanded_bottom
                        ):
                            new_x0 = min(x0, o_x0)
                            new_top = min(top, o_top)
                            new_x1 = max(x1, o_x1)
                            new_bottom = max(bottom, o_bottom)

                            if (
                                new_x0 != x0
                                or new_top != top
                                or new_x1 != x1
                                or new_bottom != bottom
                            ):
                                x0, top, x1, bottom = (
                                    new_x0, new_top, new_x1, new_bottom,
                                )
                                changed = True
                            to_remove.append(obj)

                    for obj in to_remove:
                        if obj in all_objs:
                            all_objs.remove(obj)

                padding = 5
                fx0 = max(0, x0 - padding)
                ftop = max(0, top - padding)
                fx1 = min(selected_page.width, x1 + padding)
                fbottom = min(selected_page.height, bottom + padding)

                bbox = (fx0, ftop, fx1, fbottom)
                cropped_page = selected_page.within_bbox(bbox)
                pil_img = cropped_page.to_image(resolution=150).original

                img_byte_arr = io.BytesIO()
                pil_img.save(img_byte_arr, format="PNG")
                image_bytes = img_byte_arr.getvalue()
        except Exception:
            pass

    summary_str = (
        "\n".join(summary_lines) if summary_lines else "Résumé non trouvé"
    )
    if summary_str == "Résumé non trouvé":
        full_text_list = []
        for page in pdf.pages[:2]:
            t = page.extract_text()
            if t:
                full_text_list.append(t)
        full_text = "\n".join(full_text_list)
        abstract_fallback = extract_abstract_from_text(full_text)
        if abstract_fallback and abstract_fallback != "Abstract non détecté":
            summary_str = abstract_fallback
    inventors_str = (
        ", ".join(inventors_list) if inventors_list else "Non détectés"
    )

    final_summary = translate_if_needed(summary_str)
    classes, local_tfidf_classes = fetch_suggested_classes(final_summary)
    classes_str = ", ".join(classes)

    return {
        "id": patent_id,
        "title": translate_if_needed(title),
        "inventors": inventors_str,
        "summary": final_summary,
        "classes": classes_str,
        "local_tfidf_classes": local_tfidf_classes,
        "image_bytes": image_bytes,
        "image_ext": image_ext,
    }
