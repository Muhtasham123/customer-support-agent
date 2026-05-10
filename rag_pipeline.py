import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from utils import load_dotenv

load_dotenv()

DB_PATH = "vectorstore"


# -------------------------------
# Load documents
# -------------------------------
def load_documents(file_path):
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path)
    return loader.load()


# -------------------------------
# Create vector store
# -------------------------------
def create_vector_store(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_PATH)


# -------------------------------
# Load vector store
# -------------------------------
def load_vector_store():
    if not os.path.exists(DB_PATH):
        raise Exception("Vector store not found. Upload and process first.")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    return FAISS.load_local(
        DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )


# -------------------------------
# QA Chain (LCEL)
# -------------------------------
def get_qa_chain():
    db = load_vector_store()
    retriever = db.as_retriever(search_kwargs={"k": 3})

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_template("""
You are a customer support assistant.

Answer ONLY from the provided context.
If answer not found, say: "I don't know".

Context:
{context}

Question:
{question}
""")

    chain = (
        {
            "context": retriever | format_docs,
            "question": lambda x: x
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain