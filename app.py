import streamlit as st
import os
from rag_pipeline import load_documents, create_vector_store, get_qa_chain
from utils import load_env

st.set_page_config(page_title="Customer Support Bot")

st.title("Customer Support RAG Bot")

api_key = load_env()

if not api_key:
    st.warning("Please set OPENAI_API_KEY in .env file")

uploaded_file = st.file_uploader("Upload Knowledge Base (PDF or TXT)")

if uploaded_file:
    os.makedirs("data", exist_ok=True)
    file_path = os.path.join("data", uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("File uploaded successfully")

    if st.button("Process Knowledge Base"):
        docs = load_documents(file_path)
        create_vector_store(docs)
        st.success("Knowledge base processed!")

st.divider()

query = st.text_input("Ask your question:")

if query:
    qa_chain = get_qa_chain()

    response = qa_chain.invoke(query)

    st.subheader("Answer:")
    st.write(response)