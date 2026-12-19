import os
import panel as pn
import param
from dotenv import load_dotenv, find_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import ConversationalRetrievalChain

# Initialize Panel extension
pn.extension()

# Load GOOGLE_API_KEY
load_dotenv(find_dotenv(), override=True)

# Load local HuggingFace embedding model once at startup
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def build_qa_chain(vectordb, chain_type="stuff", k=4):
    retriever = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": k})
    qa = ConversationalRetrievalChain.from_llm(
        llm=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite"),
        chain_type=chain_type,
        retriever=retriever,
        return_source_documents=True,
        return_generated_question=True,
    )
    return qa


def load_db_from_pdf(file_path, chain_type="stuff", k=4):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = text_splitter.split_documents(documents)
    # Create an in-memory Chroma DB for newly uploaded PDFs
    db = Chroma.from_documents(docs, embeddings)
    return build_qa_chain(db, chain_type=chain_type, k=k)


class ChatBotApp(param.Parameterized):
    chat_history = param.List([])
    answer = param.String("")
    db_query = param.String("")
    db_response = param.List([])

    def __init__(self, **params):
        super().__init__(**params)
        self.panels = []
        # Default to your already-embedded LinkedList notes DB
        if os.path.exists("./chroma_hf_db"):
            self.loaded_file = "LinkedList-Notes.pdf (Preloaded Chroma DB)"
            default_db = Chroma(
                persist_directory="./chroma_hf_db",
                embedding_function=embeddings,
            )
            self.qa = build_qa_chain(default_db, "stuff", 4)
        else:
            self.loaded_file = "No DB loaded yet — upload a PDF in Configure"
            self.qa = None

    def call_load_db(self, count):
        if count == 0 or file_input.value is None:
            return pn.pane.Markdown(f"**Loaded File:** {self.loaded_file}")
        file_input.save("temp.pdf")
        self.loaded_file = file_input.filename
        button_load.button_style = "outline"
        self.qa = load_db_from_pdf("temp.pdf", "stuff", 4)
        button_load.button_style = "solid"
        self.clr_history()
        return pn.pane.Markdown(f"**Loaded File:** {self.loaded_file}")

    def convchain(self, query):
        if not query:
            return pn.WidgetBox(
                pn.Row("User:", pn.pane.Markdown("", width=600)), scroll=True
            )
        if self.qa is None:
            return pn.WidgetBox(
                pn.pane.Markdown("Please upload and load a PDF in the **Configure** tab first."),
                scroll=True,
            )

        result = self.qa.invoke({"question": query, "chat_history": self.chat_history})
        self.chat_history.extend([(query, result["answer"])])
        self.db_query = result["generated_question"]
        self.db_response = result["source_documents"]
        self.answer = result["answer"]

        self.panels.extend([
            pn.Row("**User:**", pn.pane.Markdown(query, width=600)),
            pn.Row(
                "**ChatBot:**",
                pn.pane.Markdown(
                    self.answer,
                    width=600,
                    styles={"background-color": "#F6F6F6", "padding": "8px"},
                ),
            ),
        ])
        inp.value = ""
        return pn.WidgetBox(*self.panels, scroll=True)

    @param.depends("db_query")
    def get_lquest(self):
        if not self.db_query:
            return pn.Column(
                pn.Row(pn.pane.Markdown("**Last question to DB:**")),
                pn.Row(pn.pane.Str("No DB accesses so far")),
            )
        return pn.Column(
            pn.Row(pn.pane.Markdown("**Standalone DB query (rewritten with memory):**")),
            pn.pane.Str(self.db_query),
        )

    @param.depends("db_response")
    def get_sources(self):
        if not self.db_response:
            return pn.pane.Str("No retrieved chunks yet.")
        rlist = [pn.Row(pn.pane.Markdown("**Retrieved Source Chunks:**"))]
        for doc in self.db_response:
            page = doc.metadata.get("page_label", doc.metadata.get("page", "?"))
            rlist.append(pn.Row(pn.pane.Markdown(f"**Page {page}:** {doc.page_content[:300]}...")))
        return pn.WidgetBox(*rlist, width=650, scroll=True)

    @param.depends("convchain", "clr_history")
    def get_chats(self):
        if not self.chat_history:
            return pn.WidgetBox(pn.Row(pn.pane.Str("No History Yet")), width=600, scroll=True)
        rlist = [pn.Row(pn.pane.Markdown("**Current Chat History:**"))]
        for q, a in self.chat_history:
            rlist.append(pn.Row(pn.pane.Markdown(f"**Q:** {q}\n\n**A:** {a}")))
        return pn.WidgetBox(*rlist, width=650, scroll=True)

    def clr_history(self, count=0):
        self.chat_history = []
        self.panels = []


cb = ChatBotApp()

file_input = pn.widgets.FileInput(accept=".pdf")
button_load = pn.widgets.Button(name="Load DB", button_type="primary")
button_clearhistory = pn.widgets.Button(name="Clear History", button_type="warning")
button_clearhistory.on_click(cb.clr_history)
inp = pn.widgets.TextInput(placeholder="Ask a question about your notes and press Enter...")

bound_button_load = pn.bind(cb.call_load_db, button_load.param.clicks)
conversation = pn.bind(cb.convchain, inp)

tab1 = pn.Column(
    pn.Row(inp),
    pn.layout.Divider(),
    pn.panel(conversation, loading_indicator=True, height=350),
)
tab2 = pn.Column(
    pn.panel(cb.get_lquest),
    pn.layout.Divider(),
    pn.panel(cb.get_sources),
)
tab3 = pn.Column(
    pn.panel(cb.get_chats),
)
tab4 = pn.Column(
    pn.Row(file_input, button_load, bound_button_load),
    pn.Row(button_clearhistory, pn.pane.Markdown("Clears chat history to start a new topic.")),
)

dashboard = pn.Column(
    pn.Row(pn.pane.Markdown("# ChatWithYourData Bot (Gemini + Local Chroma)")),
    pn.Tabs(
        ("Conversation", tab1),
        ("Database", tab2),
        ("Chat History", tab3),
        ("Configure", tab4),
    ),
)

dashboard.servable()
