# Document Q&A & Conversational RAG Chatbot

A Retrieval-Augmented Generation (RAG) pipeline built with LangChain, ChromaDB, local HuggingFace embeddings (`all-MiniLM-L6-v2`), and Google Gemini (`gemini-3.5-flash-lite`).

## Features
- **Document Ingestion:** Splits PDFs into overlapping chunks and stores embeddings locally in ChromaDB.
- **Advanced Retrieval:** Implements MMR (Maximum Marginal Relevance), Metadata Filtering, Self-Querying, Contextual Compression, TF-IDF, and SVM retrievers.
- **Conversational Web UI:** Interactive Panel dashboard with chat history, source page inspection, and dynamic PDF uploads.

## Setup
1. Clone the repo and create a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file in the root directory and add:
   `GOOGLE_API_KEY=your_api_key_here`
4. Run the web chatbot: `panel serve chatbot_ui.py --show`
