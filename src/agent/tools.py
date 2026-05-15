from langchain.tools import tool
from src.agent.retriever import HybridRetriever
from langchain_community.tools.tavily_search import TavilySearchResults
import os

retriever = HybridRetriever()

@tool
def search_internal_knowledge(query: str):
    """Searches the internal knowledge base (PDFs) using hybrid vector and graph search. 
    Returns relevant chunks and entity relationships."""
    return retriever.get_context(query)

@tool
def search_online(query: str):
    """Performs an online search for information not found in the internal knowledge base. 
    Use this only when internal knowledge is insufficient."""
    tavily = TavilySearchResults(api_wrapper=None) # Uses TAVILY_API_KEY from env
    return tavily.invoke(query)

def get_tools():
    return [search_internal_knowledge, search_online]
