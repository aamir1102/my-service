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


from langchain_tavily import TavilySearch
def tavilySearch(user_query):
    """
    Generate a response using Tavily search tool and LLM with LCEL.
    
    Args:
        user_query (str): The user's search query
        return_urls_only (bool): If True, returns only the list of URLs from search results
        
    Returns:
        If return_urls_only is True: List of URLs from search results
        Else: dict: {'response': str, 'sources': list} - Generated response and source URLs
    """
    try:
        # Initialize Tavily search tool
        tavily_tool = TavilySearch(
            max_results=3,
            search_depth="advanced",
            include_answer=True,
            include_raw_content=False,
            include_images=False
        )
        llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
        
        # Get search results from Tavily
        print(f"Searching for: {user_query}")
        search_results = tavily_tool.invoke({"query": user_query})
        print(search_results)
        
        # Format search results into a readable context
        if not search_results:
            return [] if return_urls_only else "I couldn't find any relevant information from the web. Please try rephrasing your query."
        
        # Extract URLs from search results
        # Check if we have a 'results' key in the response
        results = search_results.get('results', []) if isinstance(search_results, dict) else search_results
        urls = [result.get('url', '') for result in results if isinstance(result, dict) and result.get('url')]
        
        print(f"Extracted URLs: {urls}")
        
        # if return_urls_only:
        #     return urls
            
        # Bind the tool to the LLM
        # llm_with_tools = llm.bind_tools([tavily_tool])
        
        # Format results for the response
        context_parts = []
        for idx, result in enumerate(results, 1):
            if isinstance(result, dict):
                title = result.get('title', 'No title')
                url = result.get('url', '')
                content = result.get('content', result.get('snippet', 'No content'))
                context_parts.append(f"{idx}. {title}\n{content}\nSource: {url}\n")
        
        search_context = "\n".join(context_parts)
        
        # Create a prompt template for generating response using LCEL
        prompt_template = """You are a helpful AI assistant with access to web search results. 
            Use the following search results to provide a comprehensive and accurate answer to the user's question.
            Cite the sources when relevant.

            Search Results:
            {search_context}

            User Question: {user_query}

            Provide a detailed and well-structured answer based on the search results above:"""
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["search_context", "user_query"]
        )
        
        # Create the LCEL chain
        chain = (
            {"search_context": lambda x: search_context, "user_query": lambda x: x}
            | prompt
            | llm
            | StrOutputParser()
        )
        
        # Generate the final response
        response = chain.invoke(user_query)
        
        # Return both the response and the source URLs
        return {
            'response': response,
            'sources': urls
        }
        
    except Exception as e:
        error_msg = f"Error with Tavily search: {str(e)}"
        print(error_msg)
        return f"I encountered an error while searching the web: {str(e)}. Please try again later."

@app.post("/search/tavily")
async def tavily_search(request: str):
    """Search the web using Tavily API."""
    try:
        result = tavilySearch(
            request
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)