import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import shutil

# Load environment variables
load_dotenv()

# Define paths
DATA_PATH = "data/"
CHROMA_DB_PATH = "chroma_db"

def main():
    """
    Main function to build the vector database.
    """
    # Check for OpenAI API Key
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY not found. Please set it in your .env file.")
    
    # 1. Clean up old database
    if os.path.exists(CHROMA_DB_PATH):
        print(f"Deleting old database at {CHROMA_DB_PATH}...")
        shutil.rmtree(CHROMA_DB_PATH)

    # 2. Load documents
    print("Loading documents...")
    loader = DirectoryLoader(DATA_PATH, glob="*.txt")
    documents = loader.load()

    # 3. Split documents into chunks
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)

    # 4. Create embeddings with OpenAI and store in Chroma
    print("Creating embeddings with OpenAI and storing in ChromaDB...")
    embeddings = OpenAIEmbeddings()
    
    Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_DB_PATH
    )
    
    print("\n--- Database built successfully! ---")
    print(f"--- Stored at: {CHROMA_DB_PATH} ---")

if __name__ == "__main__":
    main()