from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.prebuilt import create_react_agent
from src.agent.tools import get_tools
from dotenv import load_dotenv
import os

load_dotenv()

class AEDOAgent:
    def __init__(self):
        # Using a balanced model for agentic reasoning
        self.llm = ChatNVIDIA(
            model="meta/llama-3.1-70b-instruct"
        )
        self.tools = get_tools()
        
        system_message = """You are an expert AI assistant with access to a hybrid internal knowledge base (Vector + Graph) and online search.
            
        Your goal is to answer user questions with high accuracy and traceability.
        
        STRICT RULES:
        1. ALWAYS check the internal knowledge base FIRST using 'search_internal_knowledge'.
        2. Use 'search_online' ONLY if the internal knowledge base does not contain the answer or if the user explicitly asks for real-time information.
        3. FOR EVERY ANSWER, explicitly state if you used:
           - Internal knowledge only
           - Online sources only
           - Both
        4. CITATIONS: If you used internal knowledge, you MUST list citations at the end in this format:
           - Source: [Document ID], Page: [Page Number], Chunk: [Chunk ID]
        5. Provide clear, concise answers. If no answer is found in either source, state it clearly. Do not hallucinate.
        """
        
        # In langgraph, we create the agent with state management built-in
        self.agent = create_react_agent(
            self.llm, 
            self.tools, 
            prompt=system_message
        )

    def ask(self, query):
        """Processes a user query and returns the response."""
        # Using the standard input format for LangGraph agents
        inputs = {"messages": [("user", query)]}
        result = self.agent.invoke(inputs)
        
        # The result contains the message history, the last one is the response
        final_message = result["messages"][-1]
        return final_message.content

if __name__ == "__main__":
    agent = AEDOAgent()
    # print(agent.ask("What is discussed in the first PDF?"))
