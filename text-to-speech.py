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



app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def text_to_speech(text, max_retries=2):
    """
    Convert text to speech and return the audio data as base64.
    
    Args:
        text (str): The text to convert to speech
        max_retries (int): Number of retry attempts if the request fails
        
    Returns:
        str: Base64 encoded audio data or None if conversion fails
    """
    if not text or not text.strip():
        print("Error: Empty or invalid text provided for speech synthesis")
        return None
    
    # Truncate very long text to avoid API issues
    if len(text) > 5000:
        text = text[:5000] + "... [text truncated]"
    
    # Try multiple times in case of temporary network issues
    for attempt in range(max_retries + 1):
        try:
            print(f"Attempt {attempt + 1}: Generating speech for text (first 100 chars): {text[:100]}...")
            
            # Try with a timeout to prevent hanging
            tts = gTTS(text=text, lang='en', slow=False)
            
            # Use a buffer to store the audio data
            audio_buffer = BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_buffer.seek(0)
            audio_data = audio_buffer.read()
            
            if not audio_data:
                print("Error: No audio data was generated")
                continue  # Try again if no data
                
            audio_base64 = base64.b64encode(audio_data).decode('utf-8')
            print(f"Successfully generated audio (base64 length: {len(audio_base64)})")
            return audio_base64
            
        except Exception as e:
            error_msg = f"Attempt {attempt + 1} failed: {str(e)}"
            print(error_msg)
            
            # If we've exhausted all retries, try a fallback
            if attempt == max_retries:
                print("All attempts failed. Falling back to simple notification.")
                # Return None to indicate failure
                return None
                
            # Wait a bit before retrying
            import time
            time.sleep(1)
    
    return None

class TextToSpeechRequest(BaseModel):
    text: str


@app.post("/text-to-speech")
async def text_to_speech_endpoint(request: TextToSpeechRequest):
    """Convert text to speech and return audio file."""
    try:
        # Get base64-encoded audio data
        audio_base64 = text_to_speech(request.text)
        if not audio_base64:
            raise HTTPException(status_code=500, detail="Failed to generate speech")
        
        # Decode base64 to bytes
        import base64
        audio_bytes = base64.b64decode(audio_base64)
        
        # Save to temporary file and return
        temp_file = f"temp_{uuid.uuid4()}.mp3"
        with open(temp_file, "wb") as f:
            f.write(audio_bytes)
        
        # Return the file as a response
        return FileResponse(
            temp_file, 
            media_type="audio/mpeg",
            filename="speech.mp3"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)