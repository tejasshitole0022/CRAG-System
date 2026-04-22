import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from graph.pipeline import run_pipeline
from ingestion.ingest import ingest

st.set_page_config(page_title="Adaptive CRAG", page_icon="🔍", layout="wide")
st.title("🔍 Adaptive RAG with Self-Correcting Retrieval Loop")

# Sidebar - Ingest
with st.sidebar:
    st.header("📂 Ingest Documents")

    # File uploader
    uploaded_files = st.file_uploader(
        "Upload PDF / DOCX / TXT",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )
    if st.button("Ingest Uploaded Files") and uploaded_files:
        import tempfile
        with st.spinner("Ingesting..."):
            try:
                total = 0
                with tempfile.TemporaryDirectory() as tmp_dir:
                    for f in uploaded_files:
                        tmp_path = os.path.join(tmp_dir, f.name)
                        with open(tmp_path, "wb") as out:
                            out.write(f.read())
                    total = ingest(tmp_dir)
                st.success(f"✅ Ingested {total} chunks from {len(uploaded_files)} file(s)")
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()

    # Path-based ingest (optional)
    doc_path = st.text_input("Or enter file/folder path", placeholder="/path/to/docs")
    if st.button("Ingest from Path"):
        if doc_path:
            with st.spinner("Ingesting..."):
                try:
                    count = ingest(doc_path)
                    st.success(f"✅ Ingested {count} chunks")
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.warning("Enter a path first")

# Main - Query
st.subheader("Ask a Question")
query = st.text_input("Your query", placeholder="What is the main topic of the documents?")

if st.button("🚀 Ask", type="primary") and query:
    with st.spinner("Running CRAG pipeline..."):
        try:
            result = run_pipeline(query)

            # Answer
            st.markdown("### 💬 Answer")
            st.write(result["answer"])

            # Metadata row
            col1, col2, col3 = st.columns(3)
            col1.metric("Retrieval Path", result["retrieval_path"].upper())
            col2.metric("Retrieval Quality", result["retrieval_quality"])
            col3.metric("Hallucination", "⚠️ YES" if result["hallucination_flag"] else "✅ NO")

            # Sources
            if result["sources"]:
                st.markdown("### 📚 Sources")
                for s in result["sources"]:
                    st.write(f"- **[Source {s['index']}]** {s['source']}")

        except Exception as e:
            st.error(f"Pipeline error: {e}")
