import streamlit as st
import tempfile
import os
from document_processor import DocumentProcessor
from vector_store import VectorStoreManager
from llm_qa import GroundedQA

st.set_page_config(page_title="Visual RAG & Document Intelligence Studio", layout="wide")

# Custom header
st.markdown("""
    <div style="background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%); padding: 18px; border-radius: 10px; color: white; margin-bottom: 20px;">
        <h2 style="margin: 0; color: white;">⚡ Visual Document Intelligence & Reasoning Engine</h2>
        <p style="margin: 5px 0 0 0; opacity: 0.85;">Deep code walk-throughs, table parsing, and side-by-side visual grounding</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar controls
st.sidebar.header("⚙️ Configuration")
persona_mode = st.sidebar.selectbox(
    "Explanation Style",
    ["Detailed Code Walkthrough", "Academic Tutor", "Concise Extractive"]
)

uploaded_file = st.sidebar.file_uploader("Upload Question Bank / Document (PDF)", type=["pdf"])

if "qa_engine" not in st.session_state:
    st.session_state.qa_engine = GroundedQA()

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if uploaded_file and st.session_state.vector_store is None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    with st.spinner("Extracting layout, cropping visual blocks & indexing vectors..."):
        processor = DocumentProcessor(tmp_path)
        chunks = processor.extract_multimodal_data()
        
        vs = VectorStoreManager()
        vs.build_index(chunks)
        st.session_state.vector_store = vs
        st.sidebar.success(f"Indexed {len(chunks)} blocks (Text, Tables & Visual Crops)!")

    try:
        os.remove(tmp_path)
    except OSError:
        pass

if st.session_state.vector_store:
    query = st.text_input("Ask a question or request a code breakdown:", placeholder="e.g. explain the code in question 7")
    
    if query:
        with st.spinner("Analyzing document with Llama-3.3 70B & retrieving visual crops..."):
            retrieved_chunks = st.session_state.vector_store.search(query, top_k=3)
            answer, citations = st.session_state.qa_engine.generate_answer(
                query, retrieved_chunks, persona=persona_mode
            )

            col1, col2 = st.columns([6, 4])

            with col1:
                st.markdown("### 💡 Comprehensive Breakdown")
                st.markdown(answer)

            with col2:
                st.markdown("### 🔍 Visual Evidence (PDF Crops)")
                for i, cite in enumerate(citations):
                    with st.expander(f"Evidence {i+1} — Page {cite['page']} ({cite['modality'].upper()})", expanded=(i==0)):
                        st.caption(f"Raw Text Snippet: {cite['snippet']}")
                        if cite["image_crop"]:
                            st.image(cite["image_crop"], caption=f"Original Crop from Page {cite['page']}", use_container_width=True)