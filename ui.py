import streamlit as st
import requests

st.title("RAG Chatbot UI")

# Input box
user_input = st.text_input("Ask a question:")

# Button to send query
if st.button("Submit"):
    # Call your FastAPI endpoint
    response = requests.post("http://127.0.0.1:8000/ask", json={"question": user_input})
    
    if response.status_code == 200:
        st.write("Answer:", response.json().get("answer"))
    else:
        st.error("Error connecting to backend")
