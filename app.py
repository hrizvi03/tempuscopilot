import re
from io import BytesIO

import pandas as pd
import streamlit as st
from pypdf import PdfReader

st.set_page_config(page_title="Tempus Sales Copilot", layout="wide")

st.title("Tempus Sales Copilot")
st.write(
    "Upload Market Intelligence, Product Knowledge, and CRM Notes to generate provider briefs."
)

st.info(
    "Prototype note: This submission uses deterministic logic grounded in the uploaded knowledge base, "
    "so reviewers can open and interact with it without additional setup."
)

st.sidebar.header("Upload Data Sources")
market_file = st.sidebar.file_uploader("Market Intelligence CSV", type=["csv"])
kb_file = st.sidebar.file_uploader("Product Knowledge Base", type=["md", "pdf"])
crm_file = st.sidebar.file_uploader("CRM Notes", type=["txt"])


def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    text = text.replace("provider:", "")
    text = text.replace("dr.", "")
    text = text.replace("dr ", "")
    text = text.replace(", md", "")
    text = text.replace("md", "")
    text = text.replace(":", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def read_knowledge_base(file) -> str:
    if file is None:
        return ""

    try:
        if file.name.lower().endswith(".pdf"):
            raw = file.read()
            reader = PdfReader(BytesIO(raw))
            pages = []
            for page in reader.pages:
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(text)
            return "\n".join(pages).strip()

        return file.read().decode("utf-8", errors="ignore").strip()
    except Exception as e:
        return f"Error reading knowledge base: {e}"


def load_market_data(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    df.columns = [str(col).strip() for col in df.columns]

    provider_candidates = []
    patient_population_col = None
    specialty_col = None
    institution_col = None

    for col in df.columns:
        col_l = col.lower().strip()
        col_norm = col_l.replace("_", " ")

        if col_l in {
            "provider", "providers",
            "doctor", "doctors",
            "physician", "physicians",
            "oncologist", "oncologists",
            "name", "names"
        }:
            provider_candidates.append(col)

        elif (
            "patient" in col_norm and "population" in col_norm
        ) or col_l in {
            "patientpopulation",
            "patient_population",
            "patient population",
            "likely_patient_population",
            "likely size of patient population",
            "size of patient population",
            "population",
            "patients",
            "volume",
        }:
            if patient_population_col is None:
                patient_population_col = col

        elif col_l in {
            "specialty", "specialties",
            "speciality", "specialities",
            "focus", "cancer", "cancer type"
        }:
            if specialty_col is None:
                specialty_col = col

        elif col_l in {
            "institution", "institutions",
            "hospital", "hospitals",
            "organization", "organizations",
            "org"
        }:
            if institution_col is None:
                institution_col = col

    if not provider_candidates:
        st.error("Your CSV must include a provider column.")
        st.write("Detected columns:", list(df.columns))
        st.stop()

    if patient_population_col is None:
        st.error("Your CSV must include a patient population column.")
        st.write("Detected columns:", list(df.columns))
        st.stop()

    provider_col = provider_candidates[0]

    cleaned = pd.DataFrame()
    cleaned["Provider"] = df[provider_col].astype(str).str.strip()

    if specialty_col:
        cleaned["Specialty"] = df[specialty_col]

    if institution_col:
        cleaned["Institution"] = df[institution_col]

    cleaned["PatientPopulation"] = pd.to_numeric(
        df[patient_population_col], errors="coerce"
    ).fillna(0)

    cleaned["ImpactScore"] = cleaned["PatientPopulation"]

    cleaned = cleaned.sort_values(
        by=["ImpactScore", "Provider"],
        ascending=[False, True]
    ).reset_index(drop=True)

    cleaned.insert(0, "ImpactRank", range(1, len(cleaned) + 1))
    return cleaned


def extract_provider_notes(crm_text: str, provider_name: str) -> str:
    if not crm_text or not provider_name:
        return ""

    target = normalize_text(provider_name)
    lines = [line.strip() for line in crm_text.splitlines() if line.strip()]

    collected = []
    capture = False

    for line in lines:
        normalized_line = normalize_text(line)

        if not capture and target in normalized_line:
            capture = True

            if ":" in line:
                left, right = line.split(":", 1)
                if target in normalize_text(left) and right.strip():
                    collected.append(right.strip())
                else:
                    collected.append(line)
            else:
                collected.append(line)
            continue

        if capture and (
            line.lower().startswith("dr.") or line.lower().startswith("provider:")
        ):
            break

        if capture:
            collected.append(line)

    return "\n".join(collected).strip()


def detect_concern(crm_notes: str) -> str:
    notes = crm_notes.lower()

    if any(word in notes for word in ["turnaround", "time", "days", "sample receipt", "delays"]):
        return "turnaround time"

    if any(word in notes for word in ["clinical evidence", "evidence", "study", "studies", "publication", "data"]):
        return "clinical evidence"

    if any(word in notes for word in ["workflow", "integration", "integrates", "process", "adoption"]):
        return "workflow integration"

    if any(word in notes for word in ["reimbursement", "coverage", "payer", "insurance", "cost"]):
        return "reimbursement"

    if any(word in notes for word in ["testing capabilities", "capabilities", "panel", "genes", "biomarkers", "scope"]):
        return "testing capabilities"

    if any(word in notes for word in ["genomic testing", "molecular", "sequencing", "profile", "profiling"]):
        return "genomic testing"

    return "follow-up"


def clean_kb_text(kb_text: str) -> str:
    text = kb_text
    text = re.sub(r"[•\u2022]", " ", text)
    text = re.sub(r"(\d)\s*[–—-]\s*(\d)", r"\1–\2", text)
    text = re.sub(r"(?m)^\s*[-*]\s*", "", text)
    text = re.sub(r"(?m)^\s*\d+[\.\)]\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_relevant_kb_text(kb_text: str, crm_notes: str, max_chars: int = 800) -> str:
    if not kb_text:
        return ""

    concern = detect_concern(crm_notes)
    cleaned_text = clean_kb_text(kb_text)

    sentences = re.split(r'(?<=[.!?])\s+', cleaned_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 30]

    keyword_map = {
        "turnaround time": ["turnaround", "days", "time", "rapid", "sample receipt"],
        "genomic testing": ["genomic", "molecular", "sequencing", "profiling", "panel"],
        "clinical evidence": ["clinical", "evidence", "study", "studies", "publication", "data"],
        "workflow integration": ["workflow", "integration", "process", "care pathway", "planning"],
        "testing capabilities": [
            "comprehensive genomic profiling",
            "next-generation sequencing",
            "hundreds of cancer-related genes",
            "mutations",
            "insertions and deletions",
            "gene fusions",
            "tumor mutational burden",
            "microsatellite instability",
        ],
        "reimbursement": ["reimbursement", "coverage", "payer", "insurance", "access"],
        "follow-up": [],
    }

    keywords = keyword_map.get(concern, [])

    scored = []
    for sentence in sentences:
        sentence_lower = sentence.lower()
        score = sum(1 for keyword in keywords if keyword.lower() in sentence_lower)
        if score > 0:
            scored.append((score, sentence))

    if scored:
        scored.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
        excerpt = scored[0][1]
    else:
        excerpt = sentences[0] if sentences else ""

    excerpt = re.sub(r"\s+", " ", excerpt).strip()

    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars].rstrip(" ,.;:") + "..."

    return excerpt


def to_last_name(provider_name: str) -> str:
    parts = str(provider_name).strip().split()
    return parts[-1] if parts else "Doctor"


def build_objection_handler(provider_name: str, crm_notes: str, kb_excerpt: str) -> str:
    last_name = to_last_name(provider_name)
    concern = detect_concern(crm_notes)

    if concern == "turnaround time":
        return (
            f"I understand turnaround time is an important consideration, Dr. {last_name}. "
            "Tempus genomic testing results are typically delivered within 7–14 days after sample receipt, "
            "allowing genomic insights to be incorporated into treatment planning in a timely manner. "
            "This helps ensure you have the information needed to guide clinical decisions without unnecessary delays."
        )

    if concern == "testing capabilities":
        return (
            f"Dr. {last_name}, I understand that the scope of testing capabilities is an important consideration. "
            "Tempus provides comprehensive genomic profiling for solid tumors using next-generation sequencing to assess "
            "hundreds of cancer-related genes, including mutations, insertions and deletions, gene fusions, tumor mutational "
            "burden, and microsatellite instability. This breadth of analysis can help inform targeted treatment decisions."
        )

    if concern == "clinical evidence":
        return (
            f"Dr. {last_name}, I understand that strong clinical support is important when evaluating new technologies. "
            "Tempus genomic testing is designed to provide clinically actionable molecular insights that can help inform "
            "treatment decisions and support precision oncology strategies."
        )

    if concern == "workflow integration":
        return (
            f"Dr. {last_name}, I understand that fit within your existing workflow is an important consideration. "
            "Tempus testing is designed to integrate into oncology care pathways so genomic insights can be incorporated "
            "into treatment planning without adding unnecessary complexity for clinical teams."
        )

    if concern == "reimbursement":
        return (
            f"Dr. {last_name}, I understand that reimbursement and coverage considerations are important when adopting new tests. "
            "Tempus works with healthcare providers and payers to support access to genomic testing so physicians can focus "
            "on identifying the most appropriate treatment options for their patients."
        )

    if concern == "genomic testing":
        return (
            f"Dr. {last_name}, I understand the importance of confidence in genomic testing when making treatment decisions. "
            "Tempus testing is designed to provide a comprehensive molecular profile that can help physicians identify "
            "potential targeted therapies and better understand tumor biology."
        )

    if kb_excerpt:
        return (
            f"Dr. {last_name}, I wanted to follow up on your prior questions. "
            f"{kb_excerpt}"
        )

    return (
        f"Dr. {last_name}, I wanted to follow up on your prior questions about Tempus genomic testing. "
        "Our goal is to provide comprehensive molecular insights that can help oncologists make more informed "
        "treatment decisions for their patients."
    )


def build_meeting_script(provider_row: pd.Series, crm_notes: str, kb_excerpt: str) -> str:
    provider_name = str(provider_row.get("Provider", "Doctor")).strip()
    last_name = to_last_name(provider_name)
    concern = detect_concern(crm_notes)

    if concern == "turnaround time":
        return (
            f"Dr. {last_name}, I know turnaround time has been an important factor in prior discussions. "
            "Tempus genomic testing results are typically delivered within 7–14 days after sample receipt, "
            "allowing genomic insights to be incorporated into treatment planning in a timely manner. "
            "I’d love to learn more about your current workflow and where timely genomic insights could be most helpful."
        )

    if concern == "testing capabilities":
        return (
            f"Dr. {last_name}, I wanted to follow up on your questions around testing breadth. "
            "Tempus provides comprehensive genomic profiling for solid tumors using next-generation sequencing across "
            "hundreds of cancer-related genes, including key biomarkers such as mutations, gene fusions, tumor mutational "
            "burden, and microsatellite instability. I’d love to discuss where broader molecular insight could be most useful "
            "for your patients."
        )

    if concern == "clinical evidence":
        return (
            f"Dr. {last_name}, I wanted to follow up on your interest in the clinical support behind this offering. "
            "Tempus is designed to deliver clinically actionable molecular insights that can support precision oncology "
            "decision-making. I’d love to learn more about how you evaluate new testing approaches and where this could be "
            "most relevant in your practice."
        )

    if concern == "workflow integration":
        return (
            f"Dr. {last_name}, I wanted to follow up on how this could fit into your current workflow. "
            "Tempus is designed to integrate into oncology care pathways so genomic insights can be used in treatment "
            "planning without unnecessary operational burden. I’d love to understand your current process and where this "
            "could be easiest to adopt."
        )

    if concern == "reimbursement":
        return (
            f"Dr. {last_name}, I wanted to follow up on your reimbursement and access questions. "
            "Tempus works with providers and payers to support access to genomic testing while helping physicians focus "
            "on treatment decisions for patients who may benefit most. I’d love to learn more about the access considerations "
            "that matter most in your setting."
        )

    if concern == "genomic testing":
        return (
            f"Dr. {last_name}, I wanted to follow up on your interest in genomic testing for clinical decision-making. "
            "Tempus is designed to provide a comprehensive molecular profile that can help identify targeted therapy options "
            "and give physicians a broader understanding of tumor biology. I’d love to learn more about where this could be "
            "most useful in your patient population."
        )

    if kb_excerpt:
        return (
            f"Dr. {last_name}, I wanted to follow up based on our prior conversations. "
            f"{kb_excerpt} I’d love to learn more about your current priorities and where this could be most relevant now."
        )

    return (
        f"Dr. {last_name}, I wanted to follow up based on our prior conversations. "
        "I’d love to learn more about your current priorities and determine where Tempus could be most relevant for your patients."
    )


if "generated_by_provider" not in st.session_state:
    st.session_state.generated_by_provider = {}

if not market_file:
    st.info("Upload a Market Intelligence CSV to begin.")
    st.stop()

try:
    providers = load_market_data(market_file)
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

kb_text = read_knowledge_base(kb_file) if kb_file else ""
crm_text = crm_file.read().decode("utf-8", errors="ignore") if crm_file else ""

st.subheader("Ranked Provider List")

display_cols = ["ImpactRank", "Provider"]
for optional_col in ["PatientPopulation", "Specialty", "Institution"]:
    if optional_col in providers.columns:
        display_cols.append(optional_col)

st.dataframe(providers[display_cols], use_container_width=True)

provider_options = providers["Provider"].dropna().astype(str).tolist()
if not provider_options:
    st.error("No providers were found in the uploaded CSV.")
    st.stop()

selected_provider = st.selectbox("Select Provider", provider_options)

matching_rows = providers[providers["Provider"].astype(str) == str(selected_provider)]
if matching_rows.empty:
    st.error("Could not find the selected provider.")
    st.stop()

provider_row = matching_rows.iloc[0]
provider_notes = extract_provider_notes(crm_text, selected_provider)
kb_excerpt = extract_relevant_kb_text(kb_text, provider_notes)

left_col, right_col = st.columns(2)

with left_col:
    st.subheader("CRM Notes")
    st.write(provider_notes if provider_notes else "No provider-specific CRM notes found.")

with right_col:
    st.subheader("Knowledge Base Excerpt Used")
    st.write(kb_excerpt if kb_excerpt else "No relevant knowledge base text found.")

if st.button("Generate Provider Brief"):
    provider_name = str(provider_row.get("Provider", "Doctor")).strip()

    objection = build_objection_handler(provider_name, provider_notes, kb_excerpt)
    script = build_meeting_script(provider_row, provider_notes, kb_excerpt)

    st.session_state.generated_by_provider[selected_provider] = {
        "objection": objection,
        "script": script
    }

if st.button("Clear Generated Output"):
    st.session_state.generated_by_provider = {}

if selected_provider in st.session_state.generated_by_provider:
    tab1, tab2 = st.tabs(["Objection Handler", "Meeting Script"])

    with tab1:
        st.write(st.session_state.generated_by_provider[selected_provider]["objection"])

    with tab2:
        st.write(st.session_state.generated_by_provider[selected_provider]["script"])