# app.py

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Step 1: Load text file
loader = TextLoader("data/sample.txt")
documents = loader.load()

# Step 2: Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)
docs = text_splitter.split_documents(documents)

# Step 3: Create embeddings (in-memory)
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(docs, embeddings)

# Step 4: Create retriever
retriever = vectorstore.as_retriever()

# Step 5: Load LLM
llm = ChatOpenAI(temperature=0)

# Step 6: Create RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

# Step 7: Ask question
query = input("Ask a question: ")
result = qa_chain.run(query)

print("\nAnswer:\n", result)
