from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override = True)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.query_constructors.chroma import ChromaTranslator


# Modern LangChain v1.x imports for classic retrievers
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_classic.chains.query_constructor.base import AttributeInfo
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_community.retrievers import SVMRetriever, TFIDFRetriever

# 1. Load GOOGLE_API_KEY and connect to your existing Chroma DB
load_dotenv(find_dotenv())
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = Chroma(
    persist_directory="./chroma_hf_db",
    embedding_function=embedding
)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

print(f"Loaded {vectordb._collection.count()} chunks from Chroma.\n")

# --- 1. Maximum Marginal Relevance (MMR) ---
print("=== 1. MMR Search (Relevance + Diversity) ===")
question = "How do you insert or delete a node in a linked list?"
docs_mmr = vectordb.max_marginal_relevance_search(question, k=3, fetch_k=10)
for i, d in enumerate(docs_mmr):
    print(f"MMR Result {i+1} (Page {d.metadata.get('page')}): {d.page_content[:80]}...")

# --- 2. Manual Metadata Filtering ---
print("\n=== 2. Manual Metadata Filter (Page 4 -> index 3) ===")
docs_filtered = vectordb.similarity_search(
    "Explain the algorithms",
    k=2,
    filter={"page": 3}  # PyPDFLoader pages are 0-indexed
)
for d in docs_filtered:
    print("Metadata:", d.metadata)

# --- 3. Self-Query Retriever ---
from langchain_classic.retrievers.self_query.chroma import ChromaTranslator

print("\n=== 3. Self-Query Retriever ===")
metadata_field_info = [
    AttributeInfo(
        name="source",
        description="The file path of the PDF document",
        type="string",
    ),
    AttributeInfo(
        name="page",
        description="The 0-indexed page number from the LinkedList notes (e.g., page 1 is index 0, page 4 is index 3)",
        type="integer",
    ),
]
document_content_description = "Lecture notes on Linked Lists and data structures"

self_query_retriever = SelfQueryRetriever.from_llm(
    llm,
    vectordb,
    document_content_description,
    metadata_field_info,
    structured_query_translator=ChromaTranslator(),  # <-- Bypasses the broken auto-detector
    verbose=True
)
sq_docs = self_query_retriever.invoke("What algorithms are discussed on page 3?")
for d in sq_docs:
    print("Self-Query Matched Metadata:", d.metadata)


# --- 4. Contextual Compression + MMR ---
print("\n=== 4. Contextual Compression + MMR ===")
compressor = LLMChainExtractor.from_llm(llm)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 3})
)
compressed_docs = compression_retriever.invoke("What is the Algorithm InsertBegin?")
for i, d in enumerate(compressed_docs):
    print(f"\nCompressed Doc {i+1}:\n{d.page_content}")

# --- 5. Non-Vector Retrievers (TF-IDF & SVM) ---
print("\n=== 5. TF-IDF & SVM Retrievers ===")
raw_data = vectordb.get()  # Grab the text chunks already stored in Chroma
texts = raw_data["documents"]

tfidf_retriever = TFIDFRetriever.from_texts(texts)
svm_retriever = SVMRetriever.from_texts(texts, embedding)

print("TF-IDF top match:", tfidf_retriever.invoke("DeleteEnd")[0].page_content[:100])
print("SVM top match:", svm_retriever.invoke("DeleteEnd")[0].page_content[:100])
