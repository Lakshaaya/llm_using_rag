from dotenv import load_dotenv
from os import getenv, path

from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

load_dotenv()

llm = ChatGroq(
    model=getenv("MODEL_NAME"),
    api_key=getenv("GROQ_API_KEY")
)

loader = PyPDFLoader(r"C:\rag_workshopp\ceeta_scorecard.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

if path.exists("faiss_index"):
    vectordb = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
else:
    vectordb = FAISS.from_documents(chunks, embeddings)
    vectordb.save_local("faiss_index")

keyword = BM25Retriever.from_documents(chunks)
keyword.k = 4

print("Caramel AI RAG bot ready! Type quit to exit.\n")

while True:

    query = input("You: ")

    if query.lower() == "quit":
        break

    keyword_results = keyword.invoke(query)
    vector_results = vectordb.similarity_search(query, k=4)

    seen = set()
    all_docs = []

    for doc in keyword_results + vector_results:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            all_docs.append(doc)

    context = "\n".join(doc.page_content for doc in all_docs)

    prompt = f"""
Answer the question ONLY using the context below.
Provide specific details like names, dates, and numbers.

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    print(f"Caramel AI Bot: {response.content}")