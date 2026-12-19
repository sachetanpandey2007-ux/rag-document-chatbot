from dotenv import load_dotenv, find_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain

# 1. Load API key, embeddings, and existing vector store
load_dotenv(find_dotenv(), override=True)
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = Chroma(
    persist_directory="./chroma_hf_db",
    embedding_function=embedding
)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# 2. Set up ConversationBufferMemory
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# 3. Create ConversationalRetrievalChain with MMR retriever
retriever = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 4})
qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory
)

print("ChatWithYourData ready! Type 'exit' to quit.\n")
while True:
    query = input("You: ")
    if query.strip().lower() in ["exit", "quit"]:
        break
    if not query.strip():
        continue

    result = qa.invoke({"question": query})
    print(f"\nBot: {result['answer']}\n")
