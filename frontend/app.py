
import streamlit as st

from frontend.services.backend_client import get_backend_health


st.set_page_config(
    page_title="Graph RAG",
    page_icon="🔗",
    layout="wide",
)

st.title("Graph RAG")
st.caption("Knowledge Graph + Vector Retrieval System")

st.divider()

st.subheader("Infrastructure Status")

health, error = get_backend_health()

if health:
    st.success("FastAPI backend is connected.")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Backend Status", health["status"])

    with col2:
        st.metric("Service", health["service"])

else:
    st.error("Unable to connect to the FastAPI backend.")
    st.caption(f"Connection details: {error}")

st.divider()

st.subheader("Graph RAG Workspace")

st.info(
    "The Graph RAG frontend infrastructure is operational. "
    "Document ingestion, graph exploration, retrieval, "
    "and answer generation will be implemented in later phases."
)
