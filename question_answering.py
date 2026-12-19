from dotenv import load_dotenv, find_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA

# 1. Load GOOGLE_API_KEY and connect to your existing Chroma DB
load_dotenv(find_dotenv(), override=True)
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = Chroma(
    persist_directory="./chroma_hf_db",
    embedding_function=embedding
)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

print("Total chunks in DB:", vectordb._collection.count())

# --- 1. Basic RetrievalQA Chain ("stuff" chain type by default) ---
print("\n=== 1. Basic RetrievalQA ===")
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 4})
)
question = "What are the main operations or topics covered in these Linked List notes?"
result = qa_chain.invoke({"query": question})
print("Answer:\n", result["result"])

# --- 2. Custom Prompt Template + Return Source Documents ---
print("\n=== 2. Custom Prompt + Source Citations ===")
template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer. 
Use three sentences maximum. Keep the answer as concise as possible.

{context}
Question: {question}
Helpful Answer:"""

QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

qa_chain_prompt = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    return_source_documents=True,
    chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
)

question2 = "Is Stack using Linked List covered in these notes?"
result2 = qa_chain_prompt.invoke({"query": question2})
print("Answer:\n", result2["result"])
print("Source Page:", result2["source_documents"][0].metadata.get("page_label"))

# --- 3. Other Chain Types: 'map_reduce' and 'refine' ---
# Note: These make multiple LLM calls per query, so we restrict k=2 to keep it fast.
print("\n=== 3. Map-Reduce & Refine Chain Types ===")
qa_chain_mr = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(search_kwargs={"k": 2}),
    chain_type="map_reduce"
)
print("Map-Reduce Answer:\n", qa_chain_mr.invoke({"query": question2})["result"])

qa_chain_refine = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(search_kwargs={"k": 2}),
    chain_type="refine"
)
print("\nRefine Answer:\n", qa_chain_refine.invoke({"query": question2})["result"])

# --- 4. Demonstrating RetrievalQA Limitation (No Memory) ---
print("\n=== 4. Demonstrating No Conversational Memory ===")
print("Q1:", question2)
print("A1:", qa_chain.invoke({"query": question2})["result"])

follow_up = "Can you write the C code for pushing an element onto it?"
print("\nQ2 (Follow-up without history):", follow_up)
print("A2:", qa_chain.invoke({"query": follow_up})["result"])
