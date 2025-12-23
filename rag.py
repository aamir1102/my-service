from fastapi import FastAPI, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional
from pydantic import BaseModel
import os

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, WebBaseLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from fastapi.responses import JSONResponse, FileResponse
import tempfile
import uuid

from gtts import gTTS
from io import BytesIO
import base64

load_dotenv()

# Initialize embeddings and LLM
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")

app = FastAPI(title="GenAI Microservice",
         description="Contains all the genai microservices")

# Global variable to store the vector database instance
vector_db = None

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def extract_text_from_url(url):
    """
    Extract text content from a given URL using WebBaseLoader.
    
    Args:
        url (str): The URL to extract text from
        
    Returns:
        list: List of Document objects containing the extracted text
        
    Raises:
        Exception: If there's an error loading or processing the URL
    """
    try:
        # Validate URL format
        if not url.startswith(('http://', 'https://')):
            url = f'https://{url}'
            
        # Configure WebBaseLoader with custom settings
        loader = WebBaseLoader(
            web_path=url,
            # Add any additional configuration here if needed
            # e.g., continue_on_failure=True,
            #       requests_per_second=2,
        )
        
        # Load and return documents
        return loader.load()
        
    except Exception as e:
        raise Exception(f"Error processing URL {url}: {str(e)}")

def extract_ppt(file_path):
    """
    Extract text from a PowerPoint presentation file and return as LangChain Documents.
    
    Args:
        file_path (str): Path to the PowerPoint (.pptx) file
        
    Returns:
        list: List of LangChain Document objects, one per slide
    """
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    from langchain_core.documents import Document
    import os
    
    prs = Presentation(file_path)
    docs = []
    
    for slide_index, slide in enumerate(prs.slides, 1):
        slide_text = ""
        
        # Process all shapes in the slide
        for shape in slide.shapes:
            # Handle text in shapes
            if hasattr(shape, "text") and shape.text.strip():
                slide_text += " " + shape.text.strip()
            
            # Handle grouped shapes
            elif shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                for s in shape.shapes:
                    if hasattr(s, "text") and s.text.strip():
                        slide_text += " " + s.text.strip()
            
            # Handle tables
            elif shape.shape_type == MSO_SHAPE_TYPE.TABLE:
                for row in shape.table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        slide_text += "\n" + " | ".join(row_text)
        
        # Create document with metadata
        if slide_text.strip():
            metadata = {
                "source": os.path.abspath(file_path),
                "page": slide_index,
                "title": f"Slide {slide_index}"
            }
            docs.append(Document(page_content=slide_text.strip(), metadata=metadata))
    
    print(docs)
    
    return docs

from langchain_community.document_loaders import Docx2txtLoader

def extract_word(file_path):
    loader = Docx2txtLoader(file_path)
    word_documents = loader.load()
    
    return word_documents

from langchain_community.document_loaders import PyPDFLoader

def extract_pdf(file_path):
    loader=PyPDFLoader(file_path)
    docs = loader.load()
    print(docs)
    return docs

def extract_text_from_file(file):
    """Extract text from various file types including PDF, DOCX, PPTX, and images."""
    documents = []
    
    # Get the file extension from the filename
    file_extension = file.filename.split('.')[-1].lower() if file.filename else ''
    
    if not file_extension:
        raise ValueError("File must have an extension")
    
    try:
        # Create a temporary file to save the uploaded file content
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}") as tmp_file:
            # Read the file content and write to temporary file
            file_content = file.file.read()
            tmp_file.write(file_content)
            tmp_file_path = tmp_file.name
        
        try:
            if file_extension == 'pdf':
                documents = extract_pdf(tmp_file_path)
                # Update metadata to use original filename
                for doc in documents:
                    doc.metadata['source'] = file.filename
                
            elif file_extension == 'docx':
                documents = extract_word(tmp_file_path)
                # Update metadata to use original filename
                for doc in documents:
                    doc.metadata['source'] = file.filename
                
            elif file_extension in ['pptx', 'ppt']:
                documents = extract_ppt(tmp_file_path)
                # Update metadata to use original filename
                for doc in documents:
                    doc.metadata['source'] = file.filename
                        
            elif file_extension in ['jpg', 'jpeg', 'png']:
                # For images, we'll just store the filename for now
                doc = Document(
                    page_content=f"[Image: {file.filename}]",
                    metadata={"source": file.filename, "type": "image"}
                )
                documents.append(doc)
                
        finally:
            # Clean up the temporary file
            try:
                os.unlink(tmp_file_path)
            except:
                pass
                
    except Exception as e:
        raise Exception(f"Error processing {file.filename}: {str(e)}")
        
    return documents


from langchain_core.documents import Document
@app.post("/extract/file", response_model=List[Document])
async def extract_text_file(file: UploadFile):
    """Extract text from uploaded file (PDF, DOCX, PPTX, images)."""
    try:
        documents = extract_text_from_file(file)
        return documents
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# 2. Extract Text from URL
@app.post("/extract/url", response_model=List[Document])
async def extract_text_url(urls: List[str]):
    """Extract text from one or more URLs."""
    try:
        all_docs = []
        for url in urls:
            docs = extract_text_from_url(url)
            all_docs.extend(docs)
        return all_docs
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def process_documents(documents:List[Document]):
    """
    Process all uploaded files and website URLs to create a vector database.
    
    Args:
        uploaded_files: List of uploaded file objects
        website_urls: List of website URLs (optional)
        
    Returns:
        tuple: (success: bool, message: str, db: Chroma)
    """
    global vector_db
    try:
        # all_documents = []
        
        # Process uploaded files
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            is_separator_regex=False,
        )
        chunks = text_splitter.split_documents(documents)
        
        # Create in-memory vector store
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory="./chroma_db"
        )
        
        return True, f"Successfully processed {len(chunks)} document chunks.", vector_db
        
    except Exception as e:
        return False, f"Error processing documents: {str(e)}", None
    

@app.post("/process/documents")
async def process_docs_endpoint(documents: List[Document]):
    """Process documents and store in vector database."""
    try:
        success, message, vector_db = process_documents(documents)
        if not success:
            raise HTTPException(status_code=400, detail=message)
            
        # Get the chunks from the vector store
        chunks = vector_db.get()
        
        return {
            "status": "success",
            "message": message,
            "chunks": chunks,
            "chunk_count": len(chunks.get('documents', [])) if chunks else 0
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def get_mock_response(user_input, db=None):
    """Generate a response using RAG with the vector database.
    
    Args:
        user_input (str): The user's query
        db: Optional vector database instance. If None, uses the global vector_db
        
    Returns:
        dict: Dictionary containing response text and sources
            {
                'response': str,  # The generated response
                'sources': list   # List of source documents with metadata
            }
    """

    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
    try:
        # Get relevant documents from the database
        if db is None:
            if os.path.exists("./chroma_db"):
                db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
            else:
                db = vector_db
            
        if db is None:
            return {
                'response': "I don't have any knowledge base to reference. Please upload some documents first.",
                'sources': []
            }
            
        # Get the most relevant documents
        docs = db.similarity_search(user_input, k=3)
        
        if not docs:
            return {
                'response': "I couldn't find any relevant information in the knowledge base to answer your question.",
                'sources': []
            }
            
        # Extract unique sources from documents
        sources = []
        seen_sources = set()
        
        for doc in docs:
            source = doc.metadata.get('source', 'Unknown Source')
            if source not in seen_sources:
                seen_sources.add(source)
                sources.append({
                    'source': source,
                    'page_content': doc.page_content[:200] + '...' if len(doc.page_content) > 200 else doc.page_content
                })
        
        # Format the context from the documents
        context = "\n\n".join([f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
        
        # Create a prompt template
        template = """Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        
        {context}
        
        Question: {question}
        
        helpful Answer:"""
        
        # Generate response using the LLM
        from langchain_core.prompts import PromptTemplate
        # from langchain_openai import ChatOpenAI
        
        prompt = PromptTemplate(template=template, input_variables=["context", "question"])
        embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
        llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
        
        chain = prompt | llm
        
        # Generate the response
        response = chain.invoke({"context": context, "question": user_input})
        
        return {
            'response': response.content,
            'sources': sources
        }
        
    except Exception as e:
        error_msg = f"Error generating response: {str(e)}"
        print(error_msg)  # Log the error for debugging
        return "I encountered an error while processing your request. Please try again later."


# 7. Generate RAG Response
@app.post("/rag/query")
async def rag_query(query: str):
    """Get response using RAG with the current vector database."""
    try:
        response = get_mock_response(query)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def summarize_documents(docs:List[Document]):
    """
    Summarize documents using a map-reduce approach.
    
    Args:
        docs: List of Document objects to be summarized
        
    Returns:
        str: A comprehensive summary of all documents
    """
    # 1. Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=500)
    chunks = text_splitter.split_documents(docs)
    
    # 2. Define the MAP Step
    map_prompt = PromptTemplate.from_template(
        "Write a concise summary of the following chunk of text:\n{context}\nCONCISE SUMMARY:"
    )
    map_chain = map_prompt | llm | StrOutputParser()
    
    # 3. Define the REDUCE Step
    reduce_prompt = PromptTemplate.from_template(
        "The following are concise summaries. Combine them into a single, comprehensive final summary:\n{context}\nFINAL SUMMARY:"
    )
    reduce_chain = reduce_prompt | llm | StrOutputParser()
    
    # 4. Map-Reduce Process
    # MAP: Apply the map_chain to every document chunk
    summaries = [map_chain.invoke({"context": chunk.page_content}) for chunk in chunks]
    
    # REDUCE: Combine all the summaries into a single string for the final prompt
    combined_summaries = "\n\n---\n\n".join(summaries)
    
    # FINAL REDUCE CALL
    final_summary = reduce_chain.invoke({"context": combined_summaries})
    
    return final_summary

@app.post("/get-chunks")
async def get_chunks_endpoint(db=None):
    """Get chunks from vectordb."""

    if db is None:
        if os.path.exists("./chroma_db"):
            db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
        else:
            db = None
    
    if db is None:
        return {
        'response': "I don't have any knowledge base to reference. Please upload some documents first.",
        'sources': []
    }

    chunks = db.get()
    return {"chunks": chunks}

import shutil

@app.post("/delete-vector-db")
async def delete_vector_db_endpoint():
    """Delete the vector database."""
    if os.path.exists("./chroma_db"):
        shutil.rmtree("./chroma_db")
    return {"message": "Vector database deleted successfully."}
    


@app.post("/summarize-documents")
async def summarize_docs_endpoint(documents: List[Document]):
    """Generate a summary of multiple documents."""
    try:
        docs = documents
        summary = summarize_documents(docs)
        return {"summary": summary}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)