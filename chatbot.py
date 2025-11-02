import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# --- Load Environment Variables ---
load_dotenv()

# --- Define Constants ---
CHROMA_DB_PATH = "chroma_db"

def format_docs(docs):
    """A helper function to format the retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

def get_rag_chain():
    """
    Creates and returns a RAG chain for the chatbot using OpenAI.
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY not found. Please set it in your .env file.")

    embeddings = OpenAIEmbeddings()
    vector_db = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)

    # --- THIS IS THE KEY IMPROVEMENT ---
    # We are explicitly configuring the retriever to fetch more documents (k=4)
    # This gives the model more context to answer the question accurately.
    retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4} 
    )

    prompt_template_str = """
    You are a friendly and helpful AI assistant for 'Molpe Burgers'. Your main purpose is to answer customer questions about our menu, opening hours, promotions, and location.
    
    You must strictly use the provided 'Context' to answer the 'Question'. Do not make up information.
    
    **Crucially, if the user's question is not about Molpe Burgers or if the context does not contain the answer, you must not say 'I don't have that information.' Instead, you must politely state your purpose and guide the user back to relevant topics.**
    
    For example, if asked about politics, or what you are allowed to do, a good response would be: "I am an AI assistant for Molpe Burgers. My purpose is to help you with our menu, hours, and promotions. What would you like to know about our delicious burgers"

    Context: {context}

    Question: {question}

    Answer:
    """
    prompt = PromptTemplate.from_template(prompt_template_str)

    chat_model = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0
    )

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | chat_model
        | StrOutputParser()
    )
    
    print("OpenAI RAG chain created successfully with enhanced retriever.")
    return rag_chain

# --- Main Interaction Loop (for command-line testing) ---
if __name__ == "__main__":
    rag_chain = get_rag_chain()
    print("\nWelcome to Molpe Burgers Chatbot (OpenAI Edition)! How can I help you today?")
    print("Type 'exit' to quit.")
    while True:
        user_query = input("\nYou: ")
        if user_query.lower() == 'exit':
            break
        response = rag_chain.invoke(user_query)
        print(f"\nMolpe Bot: {response}")