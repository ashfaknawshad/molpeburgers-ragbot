# 🍔 Molpe Burgers RAG Chatbot

This is a fully functional, full-stack RAG (Retrieval-Augmented Generation) chatbot built for a fictional burger joint, "Molpe Burgers". This project was my first deep dive into the world of RAG, demonstrating a complete workflow from data preparation to a web-based UI.

## ✨ Features
- **RAG Pipeline:** Ingests documents (menu, FAQ) and uses a vector database to provide context-aware answers.
- **Intelligent & Robust:** Built with LangChain and OpenAI, it understands typos and stays on topic.
- **Custom Persona:** Uses advanced prompt engineering to be a friendly, helpful brand assistant.
- **Full-Stack:** A Python/Flask backend serves the AI, and an HTML/JS frontend provides a clean chat interface.

## 🚀 Tech Stack
- **Backend:** Python, Flask
- **AI/LLM:** LangChain, OpenAI API, ChromaDB
- **Frontend:** HTML, Tailwind CSS, JavaScript

## 🔧 How to Run
1. Clone the repository.
2. Create a Python virtual environment: `python -m venv venv`
3. Activate it: `.\venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Mac/Linux)
4. Install dependencies: `pip install -r requirements.txt` *(You'll need to create this file: `pip freeze > requirements.txt`)*
5. Create a `.env` file and add your `OPENAI_API_KEY`.
6. Build the vector database: `python build_database.py`
7. Run the web server: `python app.py`
8. Open `index.html` in your browser.