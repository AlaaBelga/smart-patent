"""
IPC Classification Engine
=========================
Suggests International Patent Classification (IPC) class codes for a given
invention summary.  Four engines are tried in order:

    1. ML Classifier   — TF-IDF + Logistic Regression (requires predictor module)
    2. Local TF-IDF    — cosine-similarity search over 80 k WIPO definitions
    3. Espacenet HTTP   — live search on worldwide.espacenet.com
    4. Patentscope HTTP — live search on patentscope.wipo.int

The local TF-IDF engine is **always** run so its results can be compared with
whichever engine ultimately provides the primary suggestion.
"""

import os
import re
import urllib.parse
import time
from src.classification import predictor

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

import requests
from collections import Counter

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from deep_translator import GoogleTranslator

# ---------------------------------------------------------------------------
# NLTK resources — download once, silently
# ---------------------------------------------------------------------------
_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
]

for _path, _pkg in _NLTK_RESOURCES:
    try:
        nltk.data.find(_path)
    except LookupError:
        try:
            nltk.download(_pkg, quiet=True)
        except Exception:
            pass

# ---------------------------------------------------------------------------
# Thesaurus  (synonym expansion for WIPO vocabulary matching)
# ---------------------------------------------------------------------------
THESAURUS = {
    # ── Educational / Tasks (Legacy but kept) ────────────────────────────
    "assessment": "teaching examination testing educational quiz test",
    "task": "question problem assignment",
    "response": "answer",

    # ── Stellantis Core: Vehicles & Architecture ─────────────────────────
    "car": "vehicle motor-vehicle automobile passenger-car",
    "cars": "vehicle motor-vehicle automobile passenger-car",
    "suv": "vehicle motor-vehicle",
    "truck": "commercial-vehicle lorry",
    "chassis": "frame undercarriage vehicle-body suspension mounting",
    "underbody": "chassis body frame mounting undercarriage",
    "underfloor": "chassis body frame mounting undercarriage",
    "packaging": "arrangement mounting installation positioning",

    # ── Stellantis Powertrain & Electrification (EV, PHEV) ───────────────
    "ev": "electric-vehicle motor-vehicle electrically-propelled",
    "bev": "electric-vehicle battery-electric motor-vehicle",
    "phev": "hybrid-vehicle plug-in electric-vehicle",
    "mhev": "hybrid-vehicle mild-hybrid electric-vehicle",
    "hybrid": "hybrid-vehicle combustion-electric",
    "powertrain": "drive-train transmission propulsion propulsion-unit",
    "drivetrain": "drive-train transmission propulsion propulsion-unit",
    "gearbox": "transmission gearing speed-change",
    "battery": "accumulator electric-battery secondary-cell",
    "batteries": "accumulator electric-battery secondary-cell",
    "pack": "battery-pack accumulator-pack",
    "charging": "charge accumulator-charging power-supply",
    "inverter": "converter dc-ac conversion electric-power",
    "converter": "dc-dc electric-power transformation",

    # ── Stellantis ICE & Gas (CNG, Hydrogen) ─────────────────────────────
    "engine": "internal-combustion motor piston-engine",
    "cng": "gas gas-tank cylinder fuel-tank vessel accumulator",
    "cylinder": "tank gas-tank fuel-tank vessel cylinder engine-cylinder",
    "fuel": "combustion gasoline diesel petroleum liquid-fuel",
    "hydrogen": "fuel-cell electrochemical clean-energy gas-storage",
    "exhaust": "emission exhaust-gas muffler catalytic-converter",

    # ── Stellantis ADAS & Autonomous ─────────────────────────────────────
    "adas": "driver-assistance autonomous automatic-control navigation",
    "autonomous": "automatic driverless self-driving navigation",
    "lidar": "laser-radar optical-ranging distance-measuring",
    "radar": "radio-frequency obstacle-detection sensing",
    "camera": "image-sensor imaging video driver-assistance",
    "sensor": "detector transducer measurement sensing",

    # ── Stellantis Infotainment & Interior ───────────────────────────────
    "infotainment": "display multimedia audio dashboard user-interface",
    "touchscreen": "touch-panel display interactive",
    "hud": "head-up-display optical projection windshield",
    "hvac": "air-conditioning heating ventilation climate-control",
    "seat": "seating vehicle-seat backrest",

    # ── Electronics & Semiconductors ─────────────────────────────────────
    "chip": "semiconductor integrated-circuit wafer die",
    "ecu": "electronic-control-unit microprocessor controller",
    "pcb": "printed-circuit-board wiring",

    # ── French Stellantis Terminology → English ──────────────────────────
    "moteur": "motor engine internal-combustion drive",
    "capteur": "sensor detector transducer",
    "soupape": "valve",
    "engrenage": "gear gearbox transmission",
    "tuyau": "pipe tube conduit",
    "pompe": "pump",
    "frein": "brake braking",
    "freinage": "brake braking",
    "embrayage": "clutch coupling",
    "refroidissement": "cooling coolant heat-exchange",
    "chauffage": "heating heater thermal",
    "véhicule": "vehicle motor-vehicle automobile",
    "vehicule": "vehicle motor-vehicle automobile",
    "batterie": "battery accumulator electric-battery",
    "réseau": "network grid system",
    "reseau": "network grid system",
    "boîte": "transmission gearbox gearing",
    "boite": "transmission gearbox gearing",
    "vitesse": "speed gear",
    "vitesses": "speed gear",
    "groupe": "powertrain assembly unit",
    "motopropulseur": "powertrain propulsion-unit",
    "calculateur": "ecu electronic-control-unit controller",
    "faisceau": "wiring harness cable",
    "volant": "steering-wheel steering",
    "essieu": "axle suspension",
}


# ---------------------------------------------------------------------------
# Text cleaning helpers
# ---------------------------------------------------------------------------

def clean_summary_for_search(text, vectorizer=None):
    """
    Cleans the summary (supporting both English and French) by removing punctuation,
    stopwords, and filtering/lemmatizing to keep only the core technical concepts.
    If a TF-IDF vectorizer is provided, extracts the keywords with the highest IDF scores.
    """
    if not text or "Résumé non trouvé" in text or "Résumé non détecté" in text:
        return []

    # TF-IDF keyword extraction if vectorizer is provided
    if vectorizer is not None:
        clean_text = re.sub(r'[^a-z\s-]', '', text.lower())
        words = [w for w in clean_text.split() if len(w) > 2]
        
        # Calculate TF-IDF representation of the text
        try:
            tfidf_vector = vectorizer.transform([" ".join(words)])
            dense_vector = tfidf_vector.todense().tolist()[0]
            
            # Match words in input text to vocabulary and collect their weights
            word_weights = []
            seen = set()
            for word in words:
                if word in vectorizer.vocabulary_ and word not in seen:
                    seen.add(word)
                    idx = vectorizer.vocabulary_[word]
                    weight = dense_vector[idx]
                    if weight > 0:
                        word_weights.append((word, weight))
                        
            # Sort by weight in descending order and return top_n
            word_weights.sort(key=lambda x: x[1], reverse=True)
            if word_weights:
                return [word for word, weight in word_weights[:5]]
        except Exception as e:
            print(f"Error in TF-IDF extraction: {e}")
            pass # Fallback to POS tagger below
            
    # 1. Normalize case and clean characters
    text = text.lower()
    # Keep letters, spaces, hyphens, and French accents
    text = re.sub(r'[^a-zàâäéèêëîïôöùûüç\s-]', '', text)
    
    # 2. Detect language
    french_indicators = {"les", "des", "dans", "sont", "pour", "avec", "du", "sur", "cette", "par", "qui", "que", "le", "la", "un", "une"}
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
        lemmatizer = WordNetLemmatizer()
        pos_tags = nltk.pos_tag(filtered_tokens)
        for word, tag in pos_tags:
            if tag.startswith("NN") or tag.startswith("JJ"):
                lemma = lemmatizer.lemmatize(word)
                if lemma not in essential_keywords:
                    essential_keywords.append(lemma)

    return essential_keywords[:5]


# ---------------------------------------------------------------------------
# TF-IDF index (cached for the Streamlit session)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_tfidf_and_data(csv_path=None):
    """
    Loads WIPO IPC definitions dataset, fits TF-IDF vectorizer with
    unigram+bigram support, and returns (dataframe, vectorizer, tfidf_matrix)
    for quick expansion and local cosine-similarity search.
    """
    if csv_path is None:
        csv_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "classes", "ipc_definitions.csv"
        )
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            df["definition_clean"] = df["definition"].fillna("").astype(str).str.lower()
            definitions = df["definition_clean"].tolist()
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            tfidf_matrix = vectorizer.fit_transform(definitions)
            return df, vectorizer, tfidf_matrix
        except Exception as e:
            print(f"Error fitting and caching TF-IDF data: {e}")
    return None, None, None


# ---------------------------------------------------------------------------
# IPC code helpers
# ---------------------------------------------------------------------------

def roll_up_to_main_group(class_code: str) -> str:
    """
    Rolls up a granular subclass-group code (e.g. H01M 10/42)
    to its parent main group representation (e.g. H01M 10/00).
    """
    clean = re.sub(r"\s+", "", class_code)
    match = re.match(r"^([A-H]\d{2}[A-Z])(\d+)/", clean)
    if match:
        subclass = match.group(1)
        group = match.group(2)
        return f"{subclass} {group}/00"
    return class_code


def format_class_code_for_txt(class_code):
    """Formats standard class code (like H01M 10/42) to WIPO text file format (H01M0010420000)."""
    clean = re.sub(r"\s+", "", class_code)
    match = re.match(r"^([A-H]\d{2}[A-Z])(\d+)/(\d+)$", clean)
    if match:
        subclass = match.group(1)
        group = match.group(2)
        subgroup = match.group(3)
        group_padded = group.zfill(4)
        subgroup_padded = subgroup.ljust(6, "0")
        return f"{subclass}{group_padded}{subgroup_padded}"
    return None


def lookup_ipc_description(class_code):
    """Looks up the definition of an IPC class in local section txt files."""
    if not class_code:
        return ""
    class_code = class_code.strip()
    if not class_code:
        return ""

    section_letter = class_code[0].upper()
    if section_letter not in "ABCDEFGH":
        return ""

    filename = f"EN_ipc_section_{section_letter}_title_list_20260101.txt"
    base_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(base_dir, "classes", filename)
    if not os.path.exists(filepath):
        return ""

    keys_to_try = []
    formatted_key = format_class_code_for_txt(class_code)
    if formatted_key:
        keys_to_try.append(formatted_key)

    stripped_code = re.sub(r"\s+", "", class_code)
    keys_to_try.append(stripped_code)
    keys_to_try.append(class_code)

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if "\t" in line:
                    parts = line.strip().split("\t", 1)
                    if len(parts) == 2:
                        code_in_file, desc = parts[0], parts[1]
                        if code_in_file in keys_to_try:
                            return desc
    except Exception:
        pass

    # 2. Fallback: Search the 80k definitions CSV file
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(base_dir, "classes", "ipc_definitions.csv")
        if os.path.exists(csv_path):
            import pandas as pd
            df = pd.read_csv(csv_path)
            stripped_class = re.sub(r"\s+", "", class_code).lower()
            df['clean_group'] = df['main_group'].fillna("").astype(str).str.replace(r"\s+", "", regex=True).str.lower()
            match_row = df[df['clean_group'] == stripped_class]
            if not match_row.empty:
                return str(match_row.iloc[0]['definition']).strip()
    except Exception as e:
        print(f"CSV lookup fallback failed: {e}")

    return ""


# ---------------------------------------------------------------------------
# Local TF-IDF search (Engine 2)
# ---------------------------------------------------------------------------

def _run_local_tfidf_search(expanded_summary, csv_path=None):
    """
    Runs Engine 2 — local TF-IDF cosine-similarity search over WIPO
    definitions.  Returns up to 4 class codes or an empty list.
    """
    df, vectorizer, tfidf_matrix = load_tfidf_and_data(csv_path)
    if df is None:
        return []

    try:
        summary_vec = vectorizer.transform([expanded_summary])
        sims = cosine_similarity(summary_vec, tfidf_matrix)[0]

        # Hierarchical weighting: boost specific group codes over
        # broad section/class/subclass headers
        code_lengths = df["class_code"].str.replace(" ", "").str.len()
        depth_bonus = 1.0 + (code_lengths / code_lengths.max()) * 0.5
        weighted_sims = sims * depth_bonus.values

        # Aggregate scores by main group
        group_scores = Counter()
        for i, score in enumerate(weighted_sims):
            if score > 0.01:
                rolled = roll_up_to_main_group(df.iloc[i]["class_code"])
                group_scores[rolled] += score

        if group_scores:
            return [item[0] for item in group_scores.most_common(4)]
    except Exception as e:
        print(f"Engine 2 local TF-IDF search error: {e}")

    return []


# ---------------------------------------------------------------------------
# Main classification entry-point
# ---------------------------------------------------------------------------

def fetch_suggested_classes(invention_summary, csv_path=None):
    """
    Suggests up to 6 IPC class codes for the given invention summary.
    Using the exact same logic as main.py (Espacenet -> Patentscope -> Rule-Based Fallback -> Default).
    Also always runs the local TF-IDF search for local comparison purposes.
    """
    if not invention_summary or any(
        x in invention_summary
        for x in ["Résumé non trouvé", "Résumé non détecté"]
    ):
        return [""], [""]

    # --- Phase 1: Local TF-IDF search (always run) for comparison/Engine 2 panel ---
    english_summary = invention_summary
    try:
        french_words = [
            " les ", " des ", " dans ", " sont ", " pour ", " avec ",
            " du ", " sur ", " le ", " la ", " de ", " contacteur ",
        ]
        if any(word in invention_summary.lower() for word in french_words):
            english_summary = GoogleTranslator(
                source="auto", target="en"
            ).translate(invention_summary)
    except Exception:
        pass

    clean_summary = re.sub(r"[^\w\s]", " ", english_summary.lower())
    words = clean_summary.split()
    expanded_words = []
    for w in words:
        expanded_words.append(w)
        if w in THESAURUS:
            expanded_words.append(THESAURUS[w])
    expanded_summary = " ".join(expanded_words)
    local_tfidf_classes = _run_local_tfidf_search(expanded_summary, csv_path)

    # Fetch vectorizer for clean_summary_for_search
    _, vectorizer, _ = load_tfidf_and_data(csv_path)

    # --- Phase 2: Main suggestions matching main.py's flow ---
    keywords = clean_summary_for_search(invention_summary, vectorizer)
    
    suggested_classes = []
    if keywords:
        query_string = " AND ".join(keywords)
        encoded_query = urllib.parse.quote(query_string)
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
        }

        # A. Espacenet query
        web_search_url = f"https://worldwide.espacenet.com/searchResults?query={encoded_query}"
        try:
            response = requests.get(web_search_url, headers=headers, timeout=5)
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

        # B. Patentscope query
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

        # C. Rule-Based Fallback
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
                for key, classes_list in domain_rules.items():
                    if key in kw:
                        fallback_set.update(classes_list)
            suggested_classes = list(fallback_set)[:6]

        # D. ML Predictor Fallback (Engine 1)
        if not suggested_classes:
            try:
                suggested_classes = predictor.predict_classes(invention_summary, top_k=4)
            except Exception:
                pass

    if not suggested_classes:
        suggested_classes = ["H01M10/42"]

    return suggested_classes, local_tfidf_classes
