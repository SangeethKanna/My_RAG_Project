import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path = "docs"):
    """Loading all text files inside docs folder"""
    print(f"Loading docs from {docs_path}")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist")
    
    #Load all .txt files from directory
    loader = DirectoryLoader(
        path= docs_path,
        glob="*.txt",
        loader_cls = TextLoader,
        loader_kwargs= {'autodetect_encoding': True}
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt file found in {docs_path}")
    
    for i,doc in enumerate(documents[:5]):
        print(f"\n Document {i+1}:")
        print(f"Source: {doc.metadata['source']}")
        print(f"Content Length : {len(doc.page_content)} characters")
        print(f"Content Preview: {doc.page_content[:100]}....")
        print(f"metadata: {doc.metadata}")

    return documents       

def split_documents(documents, chunk_size=800, chunk_overlap =0):
    """Chunking the docs with overlap"""
    print("Splitting the documents into chunks")

    text_splitter = CharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:

        for i, chunk in enumerate(chunks[:5]):
            print(f"\n---Chunk {i+1}---")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("-" *50)

        if len(chunks) >5:
            print(f"\n... and {len(chunks) - 5} more chunks")    
       
    return chunks

def create_vectore_store(chunks, persist_directory ="db/chroma_db"):
    """Creating ChromaDB Vector store """
    print("Creating embeddings and storing in chromadb")

    embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small")

    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory, 
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("--- Finished creating vector store ---")
    
    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore


def main():
    """Main ingestion pipeline"""
    print("=== RAG Document Ingestion Pipeline ===\n")

    docs_path = "docs"
    persist_directory = "db/chroma_db"

    documents = load_documents(docs_path)

    chunks = split_documents(documents)

    vectorstore = create_vectore_store(chunks, persist_directory)

    print("\n Ingestion Completed! Documents are now ready")
    return vectorstore

if __name__ == "__main__":
    main()  