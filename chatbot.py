import streamlit as st
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI # Import for OpenAI models
from langchain_core.runnables import RunnableLambda # Import RunnableLambda for explicit formatting

load_dotenv()

# --- Model Abstraction and Initialization ---
def get_llm(model_type: str, model_name: str, temperature: float, max_tokens: int):
    """
    Initializes and returns a chat model based on the provided type and name.
    Supports local (Ollama) and cloud-based (OpenAI) models.
    """
    if model_type == "Ollama":
        # Ollama models run locally. Base URL can be configured via st.secrets or default.
        ollama_base_url = st.secrets.get("OLLAMA_BASE_URL", "http://localhost:11434")
        return ChatOllama(
            base_url=ollama_base_url,
            model=model_name,
            temperature=temperature,
            num_predict=max_tokens # Use num_predict for max_tokens in Ollama
        )
    elif model_type == "OpenAI":
        # OpenAI models require an API key.
        if "OPENAI_API_KEY" not in st.secrets:
            st.error("OpenAI API key not found in Streamlit secrets. Please add it to .streamlit/secrets.toml.")
            st.stop() # Stop the app if key is missing
        return ChatOpenAI(
            model=model_name,
            api_key=st.secrets["OPENAI_API_KEY"],
            temperature=temperature,
            max_tokens=max_tokens
        )
    else:
        st.error(f"Unsupported model type: {model_type}")
        st.stop()

# --- Get or create SQL-based chat history ---
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    # Ensure the database file is created if it doesn't exist
    db_path = "chat_history.db"
    if not os.path.exists(db_path):
        open(db_path, 'a').close() # Simple way to ensure file exists
    return SQLChatMessageHistory(
        session_id=session_id,
        connection_string=f"sqlite:///{db_path}"
    )

# --- Streamlit UI Setup ---
st.set_page_config(page_title="🤖 Scalable AI Chatbot (with Memory)")
st.title("🤖 Scalable AI Chatbot (with Memory)")

# --- Sidebar for Configuration ---
with st.sidebar:
    st.header("Model Configuration")
    model_type = st.selectbox(
        "Select LLM Provider:",
        options=["Ollama", "OpenAI"],
        help="Choose between local Ollama models or cloud-based OpenAI models."
    )

    # Dynamically show model options based on provider
    if model_type == "Ollama":
        ollama_models = ["llama3.2:3b", "llama2", "mistral"] # Add more as needed
        selected_model_name = st.selectbox("Select Ollama Model:", options=ollama_models)
    elif model_type == "OpenAI":
        openai_models = ["gpt-4o", "gpt-3.5-turbo"] # Add more as needed
        selected_model_name = st.selectbox("Select OpenAI Model:", options=openai_models)

    temperature = st.slider(
        "Temperature (Creativity):",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Higher values (e.g., 0.7-1.0) make the output more random and creative. Lower values (e.g., 0.0-0.3) make it more focused and deterministic."
    )
    max_tokens = st.slider(
        "Max Output Tokens:",
        min_value=100,
        max_value=4000,
        value=1000,
        step=100,
        help="Maximum number of tokens (words/pieces of words) the model will generate in its response."
    )

    st.markdown("---")
    st.subheader("Chat History Settings")
    default_user = "Prateek"
    session_id = st.text_input("Enter your name (for chat history):", value=default_user)

    if st.button("Clear Chat History"):
        get_session_history(session_id).clear()
        st.session_state.messages = []
        st.success("Chat history cleared!")
        st.rerun() # Rerun to reflect changes immediately

# Initialize the selected LLM based on sidebar choices
llm = get_llm(model_type, selected_model_name, temperature, max_tokens)

# --- Prompt template setup (system + memory + human prompt) ---
prompt_template = ChatPromptTemplate.from_messages([
    ('system', "You are a helpful AI assistant."),
    MessagesPlaceholder(variable_name="chat_history_placeholder"), 
    ('human', "{input}")
])

# --- Chain: Explicitly format input for the prompt ---
# This RunnableLambda will take the list of messages from RunnableWithMessageHistory
# and convert it into the dictionary format expected by ChatPromptTemplate.
def format_messages_for_prompt(messages: list):
    # The last message in the list is the current human input
    current_input_message = messages[-1]
    # The rest are historical messages
    historical_messages = messages[:-1]

    return {
        "input": current_input_message.content, # Extract content for 'input'
        "chat_history_placeholder": historical_messages # Pass the list of historical messages
    }

chain = (
    RunnableLambda(format_messages_for_prompt) # Takes the list, returns a dict
    | prompt_template
    | llm
    | StrOutputParser()
)

# --- Wrap chain with memory ---

history_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_message_key="input", # This refers to the key in the initial invoke() call
    history_message_key="chat_history_placeholder" # This refers to the key where RWMH puts history
)

# --- Streamlit Session State for Display ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Load and Display previous messages from DB on initial load/session change ---
if "current_session_id" not in st.session_state or st.session_state.current_session_id != session_id:
    st.session_state.current_session_id = session_id
    st.session_state.messages = []
    db_history_on_load = get_session_history(session_id).messages
    for msg in db_history_on_load:
        role = "user" if msg.type == "human" else "assistant"
        st.session_state.messages.append({"role": role, "content": msg.content})

# Display all messages currently in st.session_state
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Chat input and Response Generation ---
user_prompt = st.chat_input("Type your message here...")

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        response_stream = history_chain.stream(
            {"input": user_prompt}, # This is the initial input to history_chain
            config={"configurable": {"session_id": session_id}}
        )
        full_response = st.write_stream(response_stream)
    
    st.session_state.messages.append({"role": "assistant", "content": full_response})
