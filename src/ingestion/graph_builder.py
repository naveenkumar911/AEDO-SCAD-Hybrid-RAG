import json
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

class GraphBuilder:
    def __init__(self):
        self.model = ChatNVIDIA(
            #model="meta/llama-3.1-405b-instruct"
            model="meta/llama-3.1-70b-instruct"
        ) # High intelligence for extraction

    def extract_triples(self, text):
        """Extracts entities and relationships from text in a structured format."""
        prompt = """
        Extract high-value entities and their relationships from the following text.
        Focus on names of people, organizations, dates, locations, and key technical concepts.
        Provide the output as a valid JSON object with two keys: "entities" and "relationships".
        "entities" should be a list of objects with "name" and "type".
        "relationships" should be a list of objects with "source", "target", and "type".
        
        Text: {text}
        
        Strict JSON Output:
        """
        
        template = PromptTemplate.from_template(prompt)
        chain = template | self.model
        
        response = chain.invoke({"text": text})
        
        try:
            # Clean response to ensure it's valid JSON
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
                
            return json.loads(content)
        except Exception as e:
            print(f"Error parsing graph extraction: {e}")
            return {"entities": [], "relationships": []}
