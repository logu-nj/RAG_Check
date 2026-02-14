from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama

from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# 1️⃣ Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# 2️⃣ Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = text_splitter.split_documents(documents)

# 3️⃣ Embeddings
embeddings = OllamaEmbeddings(model="llama3")

# 4️⃣ Vector store
vectorstore = Chroma.from_documents(
    docs,
    embeddings,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever()

# 5️⃣ LLM
llm = Ollama(model="llama3")

# 6️⃣ Prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the context below.

Context:
{context}

Question:
{input}
""")

# 7️⃣ Create RAG chain (NEW WAY)
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# 8️⃣ Ask
query = input("Ask your PDF: ")
response = retrieval_chain.invoke({"input": query})

print("\nAnswer:\n", response["answer"])
