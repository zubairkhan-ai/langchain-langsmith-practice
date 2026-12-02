
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_ollama import ChatOllama, OllamaEmbeddings

from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "RAG CHATBOT"

PDF_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "islr.pdf"
)

# 1. Load PDF
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()


# 2. Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

splits = splitter.split_documents(docs)


# 3. Create embeddings using Ollama
emb = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 4. Create FAISS vector database
vs = FAISS.from_documents(
    splits,
    emb
)

retriever = vs.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)


# 5. Create prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer ONLY from the provided context. "
        "If the answer is not found, say you don't know."
    ),
    (
        "human",
        "Question: {question}\n\nContext:\n{context}"
    )
])


# 6. Initialize Ollama LLM
llm = ChatOllama(
    model="llama3.1",
    temperature=0
)


# 7. Format retrieved documents
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


# 8. Create parallel execution
parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})


# 9. Create RAG chain
chain = parallel | prompt | llm | StrOutputParser()


# 10. Ask questions
print("PDF RAG ready. Ask a question (or type exit to quit).")

while True:
    q = input("\nQ: ").strip()

    if q.lower() in ["exit", "quit"]:
        break

    if not q:
        continue

    ans = chain.invoke(q)

    print("\nA:", ans)
