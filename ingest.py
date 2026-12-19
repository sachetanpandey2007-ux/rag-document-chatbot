from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Load your LinkedList PDF
pdf_path = r"C:\Users\sache\Downloads\LinkedList-Notes.pdf"
loader = PyPDFLoader(pdf_path)
pages = loader.load()
print(f"Loaded {len(pages)} pages.")

# 2. Split into meaningful chunks (1000 characters instead of 10 tokens)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)
docs = text_splitter.split_documents(pages)
print(f"Split into {len(docs)} chunks.")

# 3. Create local HuggingFace embeddings and save to disk
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
persist_directory = "./chroma_hf_db"

vectordb = Chroma.from_documents(
    documents=docs,
    embedding=embedding,
    persist_directory=persist_directory
)

print(f"Success! Saved {vectordb._collection.count()} chunks to {persist_directory}")
