from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Load the saved vector store from disk (no need to re-ingest)
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = Chroma(
    persist_directory="./chroma_hf_db",
    embedding_function=embedding
)

# 2. Verify document count (matches print(vectordb._collection.count()) in your notebook)
print("Total chunks in DB:", vectordb._collection.count())

# 3. Basic Similarity Search (adapted to your LinkedList PDF)
question = "How do you insert a node at the beginning of a singly linked list?"
docs = vectordb.similarity_search(question, k=3)
print(f"\nFound {len(docs)} chunks for: '{question}'")
print("Top result preview:\n", docs[0].page_content)

# 4. Observe Failure Mode 1: Duplicate or overly similar chunks
# Standard similarity_search doesn't enforce diversity.
# Fix preview: MMR (Maximal Marginal Relevance) balances relevance + diversity
mmr_docs = vectordb.max_marginal_relevance_search(question, k=3, fetch_k=10)
print("\nMMR (diverse) top result page:", mmr_docs[0].metadata)

# 5. Observe Failure Mode 2: Filtering by specific page/source metadata
# Standard similarity_search pulls from all pages even if you ask about a specific section.
question_specific = "What algorithms are covered on page 4?"
filtered_docs = vectordb.similarity_search(
    question_specific,
    k=2,
    filter={"page": 3}  # Note: PyPDFLoader uses 0-based page indexing (page 3 = Page 4)
)
print("\nFiltered search metadata:")
for doc in filtered_docs:
    print(doc.metadata)