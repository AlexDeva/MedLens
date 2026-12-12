import re

import streamlit as st
from dotenv import load_dotenv

from graph import DOWNLOAD_DISCLAIMER, build_download_report, build_medicine_graph

load_dotenv()

st.set_page_config(
    page_title="Global Medicine Registry Analyzer",
    page_icon=":material/medical_services:",
    layout="centered",
)


@st.cache_resource
def get_compiled_graph():
    return build_medicine_graph()


agent = get_compiled_graph()

st.title("MedLens", icon=":material/medical_services:")
st.caption(
    "Global medicine information for patients and clinicians. "
    "Always verify the original label."
)

with st.container(border=True):
    st.subheader("Search for a medicine", icon=":material/search:")
    with st.form("medicine_search", border=False):
        drug_query = st.text_input(
            "Medicine or active ingredient",
            placeholder="e.g., Paracetamol, Crocin, Amlodipine, Metformin, Metoprolol",
        )
        submitted = st.form_submit_button(
            "Review medicine",
            type="primary",
            icon=":material/search:",
        )

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if submitted:
    cleaned_query = drug_query.strip()
    if not cleaned_query:
        st.warning("Enter a medicine name or active ingredient to continue.")
    else:
        with st.spinner("Checking medicine registries and trusted references..."):
            st.session_state.analysis_result = agent.invoke(
                {
                    "user_query": cleaned_query,
                    "retry_count": 0,
                }
            )

result = st.session_state.analysis_result
if result:
    report = result.get("final_report") or "_No summary was generated._"
    with st.container(border=True):
        st.markdown(report)

    filename_term = re.sub(r"[^A-Za-z0-9_-]+", "-", result.get("user_query", "medicine")).strip("-")
    filename_term = filename_term[:60] or "medicine"
    st.download_button(
        "Download report",
        data=build_download_report(report),
        file_name=f"medlens-{filename_term}.md",
        mime="text/markdown",
        help="Includes references and the medical disclaimer.",
        icon=":material/download:",
    )

with st.container(border=True):
    st.subheader("Medical disclaimer", icon=":material/health_and_safety:")
    st.caption(DOWNLOAD_DISCLAIMER)
