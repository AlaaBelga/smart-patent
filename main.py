import os
import re
import io
import tempfile
import streamlit as st
import pdfplumber
from docx import Document
from docx.shared import Inches
from pptx import Presentation
from docxtpl import DocxTemplate, InlineImage
from deep_translator import GoogleTranslator
from database import save_to_local_database

# NLP and HTTP request imports
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import urllib.parse
import requests
from collections import Counter

GROQ_ABSTRACT_SYSTEM_PROMPT = (
    "Tu es un ingénieur expert. Lis ce texte technique et rédige un résumé "
    "abstrait de 5 lignes expliquant le fonctionnement global. Règle absolue : "
    "Tu dois reformuler les concepts avec tes propres mots. Ne copie-colle "
    "aucune phrase du texte original."
)

# Securely download necessary NLTK resources automatically
nltk_resources = [
    ('tokenizers/punkt', 'punkt'),
    ('tokenizers/punkt_tab', 'punkt_tab'),
    ('corpora/stopwords', 'stopwords'),
    ('corpora/wordnet', 'wordnet'),
    ('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger'),
    ('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng')
]

for path, pkg in nltk_resources:
    try:
        nltk.data.find(path)
    except LookupError:
        try:
            nltk.download(pkg)
        except Exception:
            pass

def clean_summary_for_search(text):
    """
    Cleans the summary (supporting both English and French) by removing punctuation,
    stopwords, and filtering/lemmatizing to keep only the core technical concepts.
    """
    if not text or "Résumé non trouvé" in text or "Résumé non détecté" in text or "Résumé non trouvé" in text:
        return []
        
    # 1. Normalize case and clean characters
    text = text.lower()
    # Keep letters, spaces, hyphens, and French accents
    text = re.sub(r'[^a-zàâäéèêëîïôöùûüç\s-]', '', text)
    
    # 2. Detect language
    french_indicators = {"les", "des", "dans", "sont", "pour", "avec", "du", "sur", "cette", "dans", "par", "qui", "que", "le", "la", "un", "une"}
    words_temp = text.split()
    is_french = any(w in french_indicators for w in words_temp)
    
    # 3. Tokenization
    lang = 'french' if is_french else 'english'
    tokens = word_tokenize(text, language=lang)
    
    # 4. Stopwords and noise filtering
    if is_french:
        stop_words = set(stopwords.words('french'))
        patent_stops = {
            "invention", "methode", "systeme", "appareil", "dispositif", "cede", "procede",
            "comprend", "consiste", "concerne", "fournit", "caracterise", "caracterisee",
            "aspect", "selon", "presente", "realisation", "invention", "méthode", "système",
            "procédé", "caractérisé", "caractérisée", "présente", "réalisation"
        }
    else:
        stop_words = set(stopwords.words('english'))
        patent_stops = {
            "invention", "method", "system", "apparatus", "device", 
            "discloses", "comprises", "consists", "relating", "provides",
            "characterized", "aspect", "according", "present", "embodiment"
        }
        
    stop_words.update(patent_stops)
    filtered_tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    
    essential_keywords = []
    
    if is_french:
        # For French: keep the unique filtered technical words directly since POS tagger is English-centric
        for word in filtered_tokens:
            if word not in essential_keywords:
                essential_keywords.append(word)
    else:
        # For English: use POS Tagging & Lemmatization
        lemmatizer = WordNetLemmatizer()
        pos_tags = nltk.pos_tag(filtered_tokens)
        for word, tag in pos_tags:
            if tag.startswith('NN') or tag.startswith('JJ'):
                lemma = lemmatizer.lemmatize(word)
                if lemma not in essential_keywords:
                    essential_keywords.append(lemma)
                    
    return essential_keywords[:5]

def fetch_suggested_classes(keywords):
    """
    Queries Espacenet and WIPO Patentscope with the cleaned keywords,
    finds similar patents, and extracts the most common CPC/IPC classes.
    """
    if not keywords:
        return ["H01M10/42"]  # Default automotive battery fallback
        
    query_string = " AND ".join(keywords)
    encoded_query = urllib.parse.quote(query_string)
    
    suggested_classes = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
    }
    
    # 1. Try querying Espacenet (Option B)
    web_search_url = f"https://worldwide.espacenet.com/searchResults?query={encoded_query}"
    try:
        response = requests.get(web_search_url, headers=headers, timeout=5)
        if response.status_code == 200:
            # Regex pattern to capture CPC / IPC formats (e.g., H01M10/48, B60L53/00)
            class_pattern = r'\b([A-H]\d{2}[A-Z]\s*\d+/\d+)\b'
            all_found_classes = re.findall(class_pattern, response.text)
            if all_found_classes:
                cleaned_classes = [re.sub(r'\s+', '', c) for c in all_found_classes]
                class_counts = Counter(cleaned_classes)
                most_common = class_counts.most_common(6)
                suggested_classes = [item[0] for item in most_common]
    except Exception:
        pass
        
    # 2. Live Scraper Fallback: Query WIPO Patentscope (which is open and returns identical IPC/CPC classifications)
    if not suggested_classes:
        patentscope_url = f"https://patentscope.wipo.int/search/en/result.jsf?query={encoded_query}"
        try:
            response = requests.get(patentscope_url, headers=headers, timeout=8)
            if response.status_code == 200:
                class_pattern = r'\b([A-H]\d{2}[A-Z]\s*\d+/\d+)\b'
                all_found_classes = re.findall(class_pattern, response.text)
                if all_found_classes:
                    cleaned_classes = [re.sub(r'\s+', '', c) for c in all_found_classes]
                    class_counts = Counter(cleaned_classes)
                    most_common = class_counts.most_common(6)
                    suggested_classes = [item[0] for item in most_common]
        except Exception:
            pass
            
    # 3. Rule-Based Fallback (if both offline or blocked)
    if not suggested_classes:
        kw_lower = [k.lower() for k in keywords]
        domain_rules = {
            "battery": ["H01M10/42", "H01M10/48", "B60L58/10"],
            "charging": ["B60L53/10", "B60L53/60", "H02J7/00"],
            "vehicle": ["B60L15/20", "B60K6/20"],
            "exhaust": ["F01N3/20", "B60K13/04"],
            "cng": ["F17C1/00", "B60K15/03", "F17C13/00"],
            "contacteur": ["H01H1/50", "H01H1/58", "H01H5/04"],
            "contactor": ["H01H1/50", "H01H1/58", "H01H5/04"],
            "stuck": ["H01H1/50", "H01H5/04"],
            "detection": ["G01R31/00", "G01R35/00"]
        }
        
        fallback_set = set()
        for kw in kw_lower:
            for key, classes in domain_rules.items():
                if key in kw:
                    fallback_set.update(classes)
        suggested_classes = list(fallback_set)[:6]
        
    return suggested_classes if suggested_classes else ["H01M10/42"]


def translate_if_needed(text):
    """Traduit en anglais si le texte n'est pas en français."""
    if not text.strip():
        return text
    try:
        french_words = [" les ", " des ", " dans ", " sont ", " pour ", " avec ", " du ", " sur ", " contacteur "]
        if any(word in text.lower() for word in french_words):
            return text
        return GoogleTranslator(source='auto', target='en').translate(text)
    except Exception:
        return text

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
        return "Résumé abstrait non généré : configurez GROQ_API_KEY dans Streamlit secrets ou l'environnement."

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
        return content or "Résumé abstrait non généré : réponse Groq vide."
    except Exception as exc:
        return f"Résumé abstrait non généré : erreur Groq ({exc})."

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

def extract_abstract_from_text(text):
    """Extracts the abstract block from patent text."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    abstract_headings = {
        "abstract", "abrégé", "abrege", "résumé", "resume", "resumen",
        "riassunto", "zusammenfassung"
    }
    stop_headings = [
        "claims", "claim", "revendications", "description", "background",
        "technical field", "field of the invention", "drawings", "figures",
        "detailed description", "summary of invention", "summary of the invention"
    ]

    capture = False
    collected = []
    for line in lines:
        low = line.lower().strip(": ")
        if not capture and low in abstract_headings:
            capture = True
            remainder = re.sub(r"^\s*abstract\s*[:\-]?\s*", "", line, flags=re.IGNORECASE).strip()
            if remainder and remainder.lower() != "abstract":
                collected.append(remainder)
            continue

        if capture:
            if any(low == heading or low.startswith(f"{heading}:") for heading in stop_headings):
                break
            collected.append(line)

    if not collected:
        inline_match = re.search(
            r"\babstract\b\s*[:\-]?\s*(.+?)(?=\n\s*(?:claims?|description|background|technical field)\b|$)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if inline_match:
            collected = [inline_match.group(1).strip()]

    abstract = re.sub(r"\s+", " ", "\n".join(collected)).strip()
    return abstract if abstract else "Abstract non détecté"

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

    abstract = extract_abstract_from_text(text)
    return {
        "file_name": uploaded_file.name,
        "publication_number": extract_publication_number(text, uploaded_file.name),
        "abstract": abstract,
        "reformulated_abstract": reformulate_abstract_with_groq(abstract),
    }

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

def extract_word_data(doc, uploaded_file):
    """Moteur d'extraction pour les fichiers Word (.docx)"""
    # 1. ID Extraction
    original_name = uploaded_file.name
    if "-Invention" in original_name:
        patent_id = original_name.split("-Invention")[0].strip()
    else:
        id_match = re.search(r'([a-zA-Z0-9]+)', original_name)
        patent_id = id_match.group(1) if id_match else "Inconnu"
    
    # 2. Inventors Extraction
    inventors = []
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            for idx, c in enumerate(cells):
                c_lower = c.lower()
                if len(c_lower) < 30 and (
                    any(keyword in c_lower for keyword in ["nom, pr", "name, vor", "apellidos, nom", "cognome, nom", "name, first", "surname"]) or
                    c_lower in ["nom", "name", "apellidos", "cognome", "inventeur", "erfinder", "inventore", "inventor"]
                ):
                    if idx + 1 < len(cells):
                        name = cells[idx + 1].split("\n")[0].strip()
                        if name and name not in inventors:
                            inventors.append(name)
                        break
    inventors_str = ", ".join(inventors)

    
    # 3. Title Extraction
    title = "Titre non détecté"
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    legal_triggers = ["processus vaut acceptation", "process implies acceptance", "accettazione", "akzeptiert", "aceptación", "fortführung des prozesses"]
    date_triggers = ["date de l'invention", "date of invention", "data dell", "datum der erfindung", "fecha de la invención", "erfindungsdatum"]
    
    for idx, txt in enumerate(paragraphs):
        if any(trigger in txt.lower() for trigger in legal_triggers):
            if idx + 1 < len(paragraphs):
                title = paragraphs[idx + 1]
            break
        if any(trigger in txt.lower() for trigger in date_triggers):
            if idx - 1 >= 0:
                title = paragraphs[idx - 1]
            break
            
    # 4. Summary Extraction
    summary_lines = []
    capture = False
    start_signals = ["quelques mots", "few words", "pocas palabras", "poche parole", "wenigen worten", "kurz gesagt"]
    stop_signals = [
        "résumé de l'invention", "résumé de l'invention", "summary of the invention", 
        "invention summary", "summary of invention", "resumen de la invención", 
        "resumen de la invencion", "riassunto dell'invenzione", "riepilogo dell'invenzione", 
        "zusammenfassung der erfindung", "1 – ", "1 - ", "technologies"
    ]
    
    ignore_list = [
        "donner les", "5 lignes", "veuillez", "describe las", "describe the", 
        "descrivere le", "descrivi le", "descrivi", "beschreiben sie", "indicate the", 
        "indiquer", "indicar", "indicare", "5 lines", "5 líne", "5 zeil", "5 righ", 
        "maximaal", "maximum 5", "max 5", "máximo 5", "massimo 5", "maximal 5", 
        "características", "caratteristiche", "wesentlichen merkmale"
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
    
    # 5. Extraction de la première figure technique de la Description détaillée (En évitant le logo Stellantis et les SVG)
    image_bytes = None
    image_ext = "png"
    try:
        # A. On cherche le paragraphe où commence la description détaillée
        desc_started = False
        desc_keywords = [
            "description détaillée", "description detaillee", "détail", "detail",
            "detailed description", "detaillierte beschreibung",
            "descripción detallada", "descripcion detallada", "descrizione dettagliata"
        ]
        
        target_rId = None
        for p in doc.paragraphs:
            text = p.text.strip()
            if not desc_started:
                if any(kw in text.lower() for kw in desc_keywords):
                    desc_started = True
            
            if desc_started:
                # Recherche d'un dessin relationnel dans le paragraphe
                xml_str = p._p.xml
                match = re.search(r'r:embed="([^"]+)"', xml_str)
                if match:
                    rId = match.group(1)
                    if rId in doc.part.rels:
                        rel = doc.part.rels[rId]
                        ext = rel.target_part.content_type.split("/")[-1].lower()
                        # On ignore les dessins vectoriels SVG non supportés
                        if "svg" not in ext and "svg" not in rel.target_ref.lower():
                            target_rId = rId
                            break
                            
        if target_rId and target_rId in doc.part.rels:
            rel = doc.part.rels[target_rId]
            image_bytes = rel.target_part.blob
            image_ext = rel.target_part.content_type.split("/")[-1].lower()
        else:
            # B. Repli de sécurité global
            image_counter = 0
            for rel_id, rel in doc.part.rels.items():
                if "image" in rel.target_ref:
                    ext = rel.target_part.content_type.split("/")[-1].lower()
                    if "svg" in ext or "svg" in rel.target_ref.lower():
                        continue
                    image_counter += 1
                    # On ignore l'image 1 (le logo Stellantis) et on capture l'image 2
                    if image_counter == 2:
                        image_bytes = rel.target_part.blob
                        image_ext = ext
                        break
            
            # Si le document n'a qu'une seule image non-SVG au total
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
    keywords = clean_summary_for_search(final_summary)
    classes = fetch_suggested_classes(keywords)
    classes_str = ", ".join(classes)
    
    return {
        "id": patent_id,
        "title": translate_if_needed(title),
        "inventors": inventors_str if inventors_str else "Non détectés",
        "summary": final_summary,
        "classes": classes_str,
        "image_bytes": image_bytes,
        "image_ext": image_ext
    }

def extract_pptx_data(temp_path, uploaded_file):
    """Moteur d'extraction pour les présentations PowerPoint (.pptx)"""
    prs = Presentation(temp_path)
    
    # 1. ID Extraction
    original_name = uploaded_file.name
    id_match = re.search(r'([a-zA-Z0-9_\-]+)', original_name)
    patent_id = id_match.group(1).split('-')[0].strip() if id_match else "Inconnu"
    
    # 2. Title & Inventors (Slide 1)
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
        if not re.search(r'\d{2}-\d{2}-\d{4}', txt) and len(txt) < 50:
            inventors_list.append(txt)
    inventors_str = ", ".join(inventors_list) if inventors_list else "Non détectés"

    # 3. Summary Extraction ("Invention Description")
    summary_lines = []
    capture = False
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    txt = paragraph.text.strip()
                    if "invention description" in txt.lower() or "description de l'invention" in txt.lower():
                        capture = True
                        if "–" in txt:
                            summary_lines.append(txt.split("–")[1].strip())
                        continue
                    if capture and ("5.2" in txt or "problem" in txt.lower() or "problème" in txt.lower()):
                        capture = False
                        break
                    if capture and txt:
                        if not txt.startswith("Figure"):
                            summary_lines.append(txt)
        if not capture and summary_lines:
            break
    summary_str = "\n".join(summary_lines) if summary_lines else "Résumé non trouvé"

    # 4. First Figure Extraction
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
    keywords = clean_summary_for_search(final_summary)
    classes = fetch_suggested_classes(keywords)
    classes_str = ", ".join(classes)

    return {
        "id": patent_id,
        "title": translate_if_needed(title),
        "inventors": inventors_str,
        "summary": final_summary,
        "classes": classes_str,
        "image_bytes": image_bytes,
        "image_ext": image_ext
    }

def extract_pdf_data(temp_path, uploaded_file):
    """Moteur d'extraction robuste pour les fichiers PDF (.pdf)"""
    # 1. ID Extraction
    original_name = uploaded_file.name
    id_match = re.search(r'([a-zA-Z0-9_\-]+)', original_name)
    patent_id = id_match.group(1).split('-')[0].strip() if id_match else "Inconnu"
    
    title = "Titre non détecté"
    inventors_list = []
    summary_lines = []
    
    with pdfplumber.open(temp_path) as pdf:
        # 2. Extraction du Titre et des Inventeurs via scan dynamique des pages et des tableaux
        # A. STRATÉGIE DYNAMIQUE POUR LE TITRE
        # On scanne toutes les pages pour trouver celle qui contient le déclencheur de date de l'invention
        date_triggers = ["date de l'invention", "date of invention", "data dell", "datum der erfindung", "fecha de la invención", "erfindungsdatum", "datum"]
        meta_page = None
        for page in pdf.pages:
            text = page.extract_text()
            if text and any(trigger in text.lower() for trigger in date_triggers):
                meta_page = page
                break
                
        if meta_page is not None:
            text_lines = [line.strip() for line in meta_page.extract_text().split("\n") if line.strip()]
            for idx, line in enumerate(text_lines):
                if any(trigger in line.lower() for trigger in date_triggers):
                    if idx - 1 >= 0:
                        title = text_lines[idx - 1]
                    break
        else:
            # Repli sur la ligne 1 de la page 1 si aucun déclencheur n'est trouvé
            first_page_text = pdf.pages[0].extract_text()
            if first_page_text:
                text_lines = [line.strip() for line in first_page_text.split("\n") if line.strip()]
                if text_lines:
                    title = text_lines[0]
        
        # B. STRATÉGIE POUR LES INVENTEURS : On parcourt tous les tableaux sur toutes les pages du PDF
        for page in pdf.pages:
            tables = page.extract_tables()
            for t in tables:
                for row in t:
                    cells = [str(cell).strip() for cell in row if cell is not None]
                    for idx, c in enumerate(cells):
                        c_lower = c.lower()
                        if len(c_lower) < 30 and (
                            any(keyword in c_lower for keyword in ["nom, pr", "name, vor", "apellidos, nom", "cognome, nom", "name, first", "surname"]) or
                            c_lower in ["nom", "name", "apellidos", "cognome", "inventeur", "erfinder", "inventore", "inventor"]
                        ):
                            if idx + 1 < len(cells):
                                name = cells[idx + 1].split("\n")[0].strip()
                                if name and name not in inventors_list:
                                    inventors_list.append(name)
                                break

        # 3. Extraction du Résumé Sémantique Multilingue
        capture = False
        start_signals = ["quelques mots", "few words", "pocas palabras", "poche parole", "wenigen worten", "kurz gesagt", "invention description", "description de l'invention"]
        stop_signals = [
            "résumé de l'invention", "résumé de l'invention", "summary of the invention", 
            "invention summary", "summary of invention", "resumen de la invención", 
            "resumen de la invencion", "riassunto dell'invenzione", "riepilogo dell'invenzione", 
            "zusammenfassung der erfindung", "1 – ", "1 - ", "technologies", "5.2", "problem", "problème", "zusammenfassung"
        ]
        
        ignore_list = [
            "donner les", "5 lignes", "veuillez", "describe las", "describe the", 
            "descrivere le", "descrivi le", "descrivi", "beschreiben sie", "indicate the", 
            "indiquer", "indicar", "indicare", "5 lines", "5 líne", "5 zeil", "5 righ", 
            "maximaal", "maximum 5", "max 5", "máximo 5", "massimo 5", "maximal 5", 
            "características", "caratteristiche", "wesentlichen merkmale"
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
                    if any(signal in txt.lower() for signal in start_signals):
                        capture = True
                        if "–" in txt:
                            summary_lines.append(txt.split("–")[1].strip())
                        continue
                
                if capture and any(signal in txt.lower() for signal in stop_signals):
                    capture = False
                    break
                    
                if capture:
                    if not txt.startswith("Figure") and not any(ignore in txt.lower() for ignore in ignore_list):
                        summary_lines.append(txt)
            
            if not capture and summary_lines:
                break
                
        # 4. Extraction intelligente de l'image (Premier schéma de la Description détaillée)
        image_bytes = None
        image_ext = "png"
        try:
            # Recherche de la page où commence la description détaillée
            desc_page_idx = None
            desc_keywords = [
                "description détaillée", "description detaillee", "détail", "detail",
                "detailed description", "detaillierte beschreibung",
                "descripción detallada", "descripcion detallada", "descrizione dettagliata"
            ]
            for idx, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and any(kw in text.lower() for kw in desc_keywords):
                    desc_page_idx = idx
                    break
            
            start_page_idx = desc_page_idx if desc_page_idx is not None else 0
            
            selected_img = None
            selected_page = None
            first_skipped_img = None
            first_skipped_page = None
            
            # Recherche de la première page à partir du début de la description détaillée qui contient des images candidates
            for i in range(start_page_idx, len(pdf.pages)):
                page = pdf.pages[i]
                page_candidates = []
                for j, img_obj in enumerate(page.images):
                    # On évite le premier logo Stellantis sur la page 1
                    if i == 0 and j == 0:
                        first_skipped_img = img_obj
                        first_skipped_page = page
                        continue
                    
                    w = img_obj["x1"] - img_obj["x0"]
                    h = img_obj["bottom"] - img_obj["top"]
                    area = w * h
                    page_candidates.append((area, img_obj, page))
                
                if page_candidates:
                    # On prend l'image la plus grande sur cette première page de description détaillée
                    page_candidates.sort(key=lambda x: x[0], reverse=True)
                    selected_img = page_candidates[0][1]
                    selected_page = page_candidates[0][2]
                    break
            
            # Repli global si aucun schéma n'est trouvé dans la description détaillée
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
                    global_candidates.sort(key=lambda x: x[0], reverse=True)
                    selected_img = global_candidates[0][1]
                    selected_page = global_candidates[0][2]
                elif first_skipped_img is not None:
                    selected_img = first_skipped_img
                    selected_page = first_skipped_page
                
            if selected_img is not None:
                # Initialisation de la BBox avec l'image sélectionnée
                x0 = selected_img["x0"]
                top = selected_img["top"]
                x1 = selected_img["x1"]
                bottom = selected_img["bottom"]
                
                # Regroupement récursif des éléments vectoriels voisins (rects, lignes, courbes, images)
                # pour englober et capturer le schéma complet unifié sans rognage
                threshold = 50
                all_objs = []
                for r in selected_page.rects:
                    all_objs.append((r["x0"], r["top"], r["x1"], r["bottom"]))
                for l in selected_page.lines:
                    all_objs.append((l["x0"], l["top"], l["x1"], l["bottom"]))
                for c in selected_page.curves:
                    all_objs.append((c["x0"], c["top"], c["x1"], c["bottom"]))
                for im in selected_page.images:
                    all_objs.append((im["x0"], im["top"], im["x1"], im["bottom"]))
                    
                changed = True
                while changed:
                    changed = False
                    to_remove = []
                    for obj in all_objs:
                        o_x0, o_top, o_x1, o_bottom = obj[0], obj[1], obj[2], obj[3]
                        
                        expanded_x0 = x0 - threshold
                        expanded_top = top - threshold
                        expanded_x1 = x1 + threshold
                        expanded_bottom = bottom + threshold
                        
                        if not (o_x1 < expanded_x0 or o_x0 > expanded_x1 or o_bottom < expanded_top or o_top > expanded_bottom):
                            new_x0 = min(x0, o_x0)
                            new_top = min(top, o_top)
                            new_x1 = max(x1, o_x1)
                            new_bottom = max(bottom, o_bottom)
                            
                            if (new_x0 != x0 or new_top != top or new_x1 != x1 or new_bottom != bottom):
                                x0, top, x1, bottom = new_x0, new_top, new_x1, new_bottom
                                changed = True
                            to_remove.append(obj)
                    
                    for obj in to_remove:
                        if obj in all_objs:
                            all_objs.remove(obj)
                
                # Marge de sécurité finale de 5 points
                padding = 5
                fx0 = max(0, x0 - padding)
                ftop = max(0, top - padding)
                fx1 = min(selected_page.width, x1 + padding)
                fbottom = min(selected_page.height, bottom + padding)
                
                bbox = (fx0, ftop, fx1, fbottom)
                cropped_page = selected_page.within_bbox(bbox)
                pil_img = cropped_page.to_image(resolution=150).original
                
                img_byte_arr = io.BytesIO()
                pil_img.save(img_byte_arr, format='PNG')
                image_bytes = img_byte_arr.getvalue()
        except Exception:
            pass

    summary_str = "\n".join(summary_lines) if summary_lines else "Résumé non trouvé"
    inventors_str = ", ".join(inventors_list) if inventors_list else "Non détectés"

    final_summary = translate_if_needed(summary_str)
    keywords = clean_summary_for_search(final_summary)
    classes = fetch_suggested_classes(keywords)
    classes_str = ", ".join(classes)

    return {
        "id": patent_id,
        "title": translate_if_needed(title),
        "inventors": inventors_str,
        "summary": final_summary,
        "classes": classes_str,
        "image_bytes": image_bytes,
        "image_ext": image_ext
    }

# --- Streamlit Web Interface ---
st.set_page_config(page_title="Capgemini Universal Patent Filter", layout="wide")
st.title("⚙️ Système de Filtrage Automatique Multi-Formats (DOCX / PPTX / PDF)")

searcher_input = st.text_input("👤 Opérateur / Chercheur connecté :", value="bahae mabrouk")
st.write("---")

# On autorise les trois types de fichiers !
uploaded_file = st.file_uploader("Uploader la déclaration d'invention obligatoire (.docx, .pptx ou .pdf)", type=["docx", "pptx", "pdf"])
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
        # ROUTAGE TRIPLE DYNAMIQUE
        if file_ext == "docx":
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
    extracted_data["domain"] = extracted_data.get("classes", "Non spécifié")

    similar_patents = []
    if similar_patent_files:
        with st.spinner("Extraction et reformulation des abstracts des brevets similaires..."):
            for similar_file in similar_patent_files:
                similar_patents.append(extract_similar_patent_data(similar_file))
        extracted_data["similar_patents"] = similar_patents

    st.success(f"🎉 Fichier {file_ext.upper()} traité avec succès !")
    
    # Affichage JSON propre
    st.json({k: v for k, v in extracted_data.items() if k not in ["image_bytes", "image_ext"]})
    
    # Rendu conditionnel de l'image (uniquement si le PPTX/PDF/DOCX en contient une)
    if extracted_data["image_bytes"]:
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
                
                # Nettoyage du contexte à envoyer au moteur Jinja2
                context = {
                    "id": extracted_data["id"],
                    "title": extracted_data["title"],
                    "inventors": extracted_data["inventors"],
                    "searcher": extracted_data["searcher"],
                    "summary": extracted_data["summary"],
                    "domain": extracted_data.get("domain", ""),
                    "classes": extracted_data.get("classes", "")
                }
                
                # Injection sécurisée de la figure dans la balise {{ patent_image }}
                if extracted_data["image_bytes"]:
                    image_stream = io.BytesIO(extracted_data["image_bytes"])
                    context["patent_image"] = InlineImage(doc_tpl, image_stream, width=Inches(5.5))
                else:
                    context["patent_image"] = "[Aucune image disponible]"
                
                doc_tpl.render(context)
                
                bio = io.BytesIO()
                doc_tpl.save(bio)
                document_bytes = bio.getvalue()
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
