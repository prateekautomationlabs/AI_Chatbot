import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA

# --- Load environment variables ---
load_dotenv()

st.set_page_config(page_title="🤖 PDF RAG Chatbot")
st.title("🤖 PDF RAG Chatbot")

# --- Sidebar: Model and User Config ---
with st.sidebar:
    st.header("Model & User Settings")
    model_type = st.selectbox("LLM Provider", ["Ollama", "OpenAI"])
    if model_type == "Ollama":
        ollama_models = ["llama3.2:3b", "qwen2.5:latest", "mistral"]
        selected_model = st.selectbox("Ollama Model", ollama_models)
        embedding_model = OllamaEmbeddings(model=selected_model)
    else:
        openai_models = ["gpt-4o", "gpt-3.5-turbo"]
        selected_model = st.selectbox("OpenAI Model", openai_models)
        from langchain_community.embeddings import OpenAIEmbeddings
        embedding_model = OpenAIEmbeddings(api_key=st.secrets["OPENAI_API_KEY"])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.5, 0.1)
    max_tokens = st.slider("Max Tokens", 100, 4000, 1000, 100)
    user_name = st.text_input("Your Name", value="User")
    st.markdown("---")
    st.caption("Upload PDFs and select which to use for retrieval.")

# --- PDF Upload and Selection ---
st.subheader("📄 Upload PDF Knowledge Base")
uploaded_pdfs = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
selected_docs = None
if uploaded_pdfs:
    pdf_names = [file.name for file in uploaded_pdfs]
    selected_names = st.multiselect("Select PDFs for retrieval", pdf_names, default=pdf_names)
    selected_docs = [file for file in uploaded_pdfs if file.name in selected_names]

# --- Process PDFs and Build Vectorstore ---

def process_pdfs(pdfs, embeddings, persist_dir="./chroma_langchain_db"):
    all_docs = []
    for file in pdfs:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file.read())
            loader = PyPDFLoader(tmp_file.name)
            docs = loader.load()
            all_docs.extend(docs)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = text_splitter.split_documents(all_docs)
    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    return vectorstore


# --- Performance: Cache vectorstore and retriever in session state ---
def docs_hash(docs):
    # Create a hash based on file names and sizes to detect changes
    return hash(tuple((file.name, getattr(file, 'size', None)) for file in docs)) if docs else None

if 'vectorstore_hash' not in st.session_state:
    st.session_state.vectorstore_hash = None
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'retriever' not in st.session_state:
    st.session_state.retriever = None

current_hash = docs_hash(selected_docs) if selected_docs else None
if selected_docs and current_hash != st.session_state.vectorstore_hash:
    vectorstore = process_pdfs(selected_docs, embedding_model)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 2})
    st.session_state.vectorstore = vectorstore
    st.session_state.retriever = retriever
    st.session_state.vectorstore_hash = current_hash
elif selected_docs:
    retriever = st.session_state.retriever
else:
    retriever = None

# --- LLM Setup ---
if model_type == "Ollama":
    llm = ChatOllama(
        base_url="http://localhost:11434",
        model=selected_model,
        temperature=temperature,
        max_tokens=max_tokens
    )
else:
    llm = ChatOpenAI(
        model=selected_model,
        api_key=st.secrets["OPENAI_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens
    )

# --- RetrievalQA Chain ---
qa_chain = None
if retriever:
    qa_chain = RetrievalQA.from_chain_type(llm, retriever=retriever, return_source_documents=True)

# --- Chat UI ---
if "messages" not in st.session_state:
    st.session_state.messages = []

st.subheader("💬 Chat with your PDFs")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_prompt = st.chat_input("Type your message here...")

if user_prompt and qa_chain:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = qa_chain.invoke(user_prompt)
            answer = response["result"]
            sources = set(doc.metadata.get("source", "Unknown") for doc in response.get("source_documents", []))
            answer_md = answer
            if sources:
                answer_md += "\n\n**📕 Sources Used:**\n" + "\n".join(f"- {src}" for src in sources)
            st.markdown(answer_md)
    st.session_state.messages.append({"role": "assistant", "content": answer_md})

if not retriever and uploaded_pdfs:
    st.info("Please select at least one PDF to enable chat.")

if not uploaded_pdfs:
    st.info("Upload one or more PDF files to get started.")
