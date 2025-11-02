import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# --- We are changing the imports here ---
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Load environment variables from .env file
load_dotenv()
print("Environment variables loaded.")

# Define paths
DATA_PATH = "data/"
CHROMA_DB_PATH = "chroma_db"

def load_documents():
    """Loads all text documents from the specified directory."""
    loader = DirectoryLoader(DATA_PATH, glob="*.txt")
    documents = loader.load()
    print(f"Loaded {len(documents)} documents.")
    return documents

def split_text_into_chunks(documents):
    """Splits the loaded documents into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")
    return chunks

def create_and_store_embeddings(chunks):
    """
    Creates embeddings for the text chunks using a local Hugging Face model
    and stores them in a Chroma vector database.
    """
    # --- This is the key change! We are using a local model now. ---
    print("Initializing a local Hugging Face embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("Creating and storing embeddings in ChromaDB. This might take a moment...")
    # Create a new ChromaDB database from the documents
    db = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_DB_PATH
    )
    print(f"Embeddings created and stored in '{CHROMA_DB_PATH}'")
    return db

if __name__ == "__main__":
    # 1. Load the documents
    docs = load_documents()
    
    # 2. Split the documents into chunks
    chunks = split_text_into_chunks(docs)
    
    # 3. Create embeddings and store them in ChromaDB
    create_and_store_embeddings(chunks)
    print("\nProcess complete. Your vector database is ready!")