# 🤖 Scalable AI Chatbot (with Memory)

A Streamlit-based chatbot app that supports both local (Ollama) and cloud (OpenAI) LLMs, with persistent chat history and LangSmith tracing integration.

## Features
- Choose between Ollama (local) and OpenAI (cloud) LLMs
- Persistent chat history using SQLite
- Streamlit UI with chat interface
- LangSmith tracing for debugging and analytics

## Setup

### 1. Clone the repository
```sh
git clone https://github.com/prateekautomationlabs/AI_Chatbot.git
cd <repo-folder>
```

### 2. Create a virtual environment
```sh
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```sh
pip install -r requirements.txt
```

### 4. Configure secrets and environment variables
- Edit `.env` for LangSmith:
  ```
  LANGSMITH_TRACING="true"
  LANGSMITH_ENDPOINT="https://api.smith.langchain.com"
  LANGSMITH_API_KEY="your_langsmith_api_key"
  LANGSMITH_PROJECT="your_project_name"
  ```
- Edit `.streamlit/secrets.toml` for LLM providers:
  ```toml
  OPENAI_API_KEY = "your_openai_api_key_here"
  OLLAMA_BASE_URL = "http://localhost:11434"
  ```

### 5. Run the app
```sh
streamlit run chatbot.py
```

## Notes
- For Ollama, ensure the Ollama server is running locally.
- For OpenAI, you need a valid API key.
- Chat history is stored in `chat_history.db` (SQLite).
- LangSmith tracing is enabled by default if `.env` is configured.

