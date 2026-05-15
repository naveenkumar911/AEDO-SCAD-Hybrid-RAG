from src.database.vector_db import VectorDB
from src.database.graph_db import GraphDB
from src.ingestion.graph_builder import GraphBuilder

class HybridRetriever:
    def __init__(self):
        self.vector_db = VectorDB()
        self.graph_db = GraphDB()
        self.graph_builder = GraphBuilder()

    def get_context(self, query, top_k=5):
        """
        Retrieves hybrid context: 
        1. Vector search for similar nuggets.
        2. Extract entities from query.
        3. Fetch graph neighbors for those entities.
        """
        # 1. Vector Search
        vector_results = self.vector_db.search(query, k=top_k)
        
        # 2. Graph Search (Context Expansion)
        # Extract entities from the user query to find starting points in graph
        triples = self.graph_builder.extract_triples(query)
        entities = [e["name"] for e in triples.get("entities", [])]
        
        graph_context = []
        seen_entities = set()
        for entity_name in entities:
            if entity_name in seen_entities: continue
            seen_entities.add(entity_name)
            
            neighbors = self.graph_db.get_neighbors(entity_name)
            for n_name, n_type, r_type, r_val in neighbors:
                graph_context.append(f"Entity '{entity_name}' is {r_val} '{n_name}' ({n_type}).")

        # 3. Combine and Format
        context_parts = []
        citations = []
        
        for res in vector_results:
            text = res["text"]
            meta = res["metadata"]
            cid = res["id"]
            context_parts.append(text)
            citations.append({
                "chunk_id": cid,
                "document_id": meta["document_id"],
                "page_number": meta["page_number"]
            })
            
        combined_text = "\n\n".join(context_parts)
        if graph_context:
            combined_text += "\n\nKnown relationships:\n" + "\n".join(graph_context)
            
        return {
            "context": combined_text,
            "citations": citations,
            "used_graph": len(graph_context) > 0
        }
