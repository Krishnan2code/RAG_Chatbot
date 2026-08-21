# RAG Chatbot Demo

This project demonstrates a Retrieval-Augmented Generation (RAG) chatbot implemented with the following features:  
**FastAPI** backend (`endpoint.py`). Exposes an `/ask` endpoint.  
**Streamlit** front-end (`ui.py`). Interactive chat.  
** Core logic and orchestration pipeline** (`chatbot.py`)

## Project Files:
- `endpoint.py`
- `ui.py`
- `chatbot.py`
- `requirements.txt`

## Run locally:

### Windows (Command Prompt, PowerShell or VS Code terminal)
```powershell
uvicorn endpoint:app --reload
streamlit run ui.py

```

### Mac/Linux (Bash)
```bash
uvicorn endpoint:app --reload
streamlit run ui.py

```
