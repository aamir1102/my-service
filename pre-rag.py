from fastapi import FastAPI, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional
from pydantic import BaseModel
import os

from langchain_community.document_loaders import Docx2txtLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Initialize embeddings and LLM
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")

app = FastAPI(title="RAG Service",
             description="RAG Service for document processing and analysis")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variable to store the vector store
vectorstore = None

# Pydantic models
class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    source_documents: List[dict]

# Load and process the Word document
def load_document(file_path: str):
    """Load a Word document using Docx2txtLoader"""
    try:
        loader = Docx2txtLoader(file_path)
        documents = loader.load()
        print(f"Loaded {len(documents)} document(s) from {file_path}")
        return documents
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading document: {str(e)}")

def create_embeddings_and_store(documents):
    """Split documents, create embeddings, and store in ChromaDB"""
    try:
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        splits = text_splitter.split_documents(documents)
        print(f"Split into {len(splits)} chunks")
        
        # Create ChromaDB vector store
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory="./chroma_db"
        )
        print("Vector store created and persisted to ./chroma_db")
        return vectorstore
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating embeddings: {str(e)}")

@app.get("/create-embeddings")
async def create_embeddings_endpoint():
    """Create embeddings from the Word document and store in ChromaDB"""
    global vectorstore
    
    # Path to the Word document
    doc_path = "Spaceborne Echoes.docx"
    
    if not os.path.exists(doc_path):
        raise HTTPException(
            status_code=404, 
            detail=f"Document '{doc_path}' not found. Please ensure it exists in the current directory."
        )
    
    try:
        # Load document
        documents = load_document(doc_path)
        
        # Create embeddings and store in ChromaDB
        vectorstore = create_embeddings_and_store(documents)
        
        return {
            "status": "success",
            "message": "Embeddings created and stored in ChromaDB successfully!",
            "document": doc_path,
            "chunks_created": len(vectorstore.get()['ids']) if vectorstore else 0
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating embeddings: {str(e)}")


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query the document using RAG"""
    global vectorstore
    
    if vectorstore is None:
        raise HTTPException(
            status_code=503,
            detail="Vector store not initialized. Please ensure the document is loaded."
        )
    
    try:
        # Retrieve relevant documents
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        
        # Create RAG prompt
        template = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
            If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.

            Context: {context}

            Question: {question}

            Answer:"""
        
        prompt = PromptTemplate.from_template(template)
        
        # Format documents helper function
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        # Create RAG chain
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        
        # Get answer
        answer = rag_chain.invoke(request.question)
        
        # Get source documents for reference
        source_docs = retriever.invoke(request.question)
        source_documents = [
            {
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "metadata": doc.metadata
            }
            for doc in source_docs
        ]
        
        return QueryResponse(
            answer=answer,
            source_documents=source_documents
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
