from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from dotenv import load_dotenv
import os
import base64
from IPython.display import display, HTML
from langchain_mcp_adapters.client import MultiServerMCPClient
import ssl
import httpx
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents import create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


load_dotenv(override=True)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_ENDPOINT = os.getenv("LLM_ENDPOINT")

llm = AzureChatOpenAI(
    temperature=0.1,
    openai_api_type="azure",
    azure_deployment="gpt-3.5-turbo",
    api_version="2024-10-21",
    api_key=OPENAI_API_KEY,
    azure_endpoint=LLM_ENDPOINT,
)
LEANIX_API_TOKEN = os.getenv("LEANIX_API_TOKEN")
LEANIX_MCP_URL = os.getenv("LEANIX_MCP_URL")

@app.post("/test/")
async def test_service(user_input: dict):
    user_query = user_input.get("question", "").strip()
    return {"question": user_query, "answer": "Test successful!","sources": "Summary generated from test endpoint."}
    

@app.post("/mll-leanix-mcp/")
async def leanix_mcp_microservice(user_input: dict):
    user_query = user_input.get("question", "").strip()
    original_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs['verify'] = False
        original_init(self, *args, **kwargs)

    httpx.AsyncClient.__init__ = patched_init

    lx_api_token_base64 = base64.b64encode(
        f"apitoken:{LEANIX_API_TOKEN}".encode()
    ).decode()

    client = MultiServerMCPClient(
        {
            "LeanIX MCP Remote": {
                "transport": "streamable_http",
                "url": "https://jnj.leanix.net/services/mcp-server/v1/mcp",
                "headers": {"Authorization": f"Basic {lx_api_token_base64}"},
            }
            # Add more servers as needed
        }
    )
    
    tools = await client.get_tools()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", 
        "You are an expert LeanIX assistant. Use MCP tools to retrieve fact sheet data. "
        "Prefer 'search_fact_sheet_by_name' for application queries.the max iterations of tools must not exceed 7 to avoid infinite loops. "
        ),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}")
    ])

    # Correct agent creation
    agent = create_tool_calling_agent(llm, tools, prompt)

    # Correct executor with max_iterations limit
    # Each iteration typically involves 1 tool call + 1 reasoning step
    # So 15 iterations allows for ~7-8 pagination calls
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        # max_iterations=15
    )
    
    
    
    response = await agent_executor.ainvoke({"input": f"""{user_query}If the response has has_next_page=true, use the next_cursor to fetch the next page.Continue fetching all pages until has_next_page=false."""})
    
    return {
            "question": user_query,
            "answer": response['output'] ,
            "sources": "You are getting this response from our AI Agent which are using list of tools from LeanIX MCP Server to fetch the data corresponding to your query"
        }
    
        
    
    
 