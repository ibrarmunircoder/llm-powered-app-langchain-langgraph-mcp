from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
import os

load_dotenv()

DIMENSION = 1024
embeddings = OllamaEmbeddings(
    model="qwen3-embedding",
    dimensions=DIMENSION,
)

pinecone_api_key = os.environ.get("PINECONE_API_KEY")
index_name = os.environ.get("INDEX_NAME")
pc = Pinecone(api_key=pinecone_api_key)

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(index_name)
vector_store = PineconeVectorStore(index=index, embedding=embeddings)


if __name__ == "__main__":
    print("Ingesting.........")
    loader = UnstructuredLoader(
        file_path="./mediumblog1.txt",
        chunking_strategy="basic",
        # we want to load entire file into one document at least in the beginning
        max_characters=1000000,
    )
    document = loader.load()
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    text_documents = text_splitter.split_documents(document)
    print(len(text_documents))

    vector_store.add_documents(text_documents)
