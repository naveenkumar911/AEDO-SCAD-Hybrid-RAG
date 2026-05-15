import kuzu
import os
from dotenv import load_dotenv

load_dotenv()

class GraphDB:
    _instance = None
    _db = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(GraphDB, cls).__new__(cls)
        return cls._instance

    def __init__(self, db_path=None):
        if not hasattr(self, 'initialized'):
            self.db_path = db_path or os.getenv("GRAPH_DB_PATH", os.path.join("data", "kuzu_db"))
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            if not GraphDB._db:
                GraphDB._db = kuzu.Database(self.db_path)
            self.db = GraphDB._db
            self.conn = kuzu.Connection(self.db)
            self._setup_schema()
            self.initialized = True

    def _setup_schema(self):
        """Initializes the graph schema if not exists."""
        try:
            self.conn.execute("CREATE NODE TABLE Entity(name STRING, type STRING, PRIMARY KEY (name))")
            self.conn.execute("CREATE REL TABLE RelatedTo(FROM Entity TO Entity, relationship STRING)")
            # Table to link entities back to chunks/sources
            self.conn.execute("CREATE NODE TABLE Source(chunk_id STRING, document_id STRING, page_num INT, PRIMARY KEY (chunk_id))")
            self.conn.execute("CREATE REL TABLE MentionedIn(FROM Entity TO Source)")
        except Exception as e:
            # Table already exists probably
            pass

    def add_entities_and_relationships(self, entities, relationships, source_metadata):
        """
        Adds extracted entities and their relationships to the graph.
        entities: list of (name, type)
        relationships: list of (source, target, type)
        source_metadata: (chunk_id, document_id, page_num)
        """
        chunk_id, doc_id, page_num = source_metadata
        
        # Add source node
        try:
            self.conn.execute(f"CREATE (s:Source {{chunk_id: '{chunk_id}', document_id: '{doc_id}', page_num: {page_num}}})")
        except:
            pass

        # Add entities
        for name, etype in entities:
            # Clean name for Cypher
            name = name.replace("'", "\\'")
            try:
                self.conn.execute(f"MERGE (e:Entity {{name: '{name}'}}) ON CREATE SET e.type = '{etype}'")
                self.conn.execute(f"MATCH (e:Entity {{name: '{name}'}}), (s:Source {{chunk_id: '{chunk_id}'}}) MERGE (e)-[:MentionedIn]->(s)")
            except Exception as e:
                print(f"Error adding entity {name}: {e}")

        # Add relationships
        for src, tgt, rel in relationships:
            src = src.replace("'", "\\'")
            tgt = tgt.replace("'", "\\'")
            rel = rel.replace("'", "\\'")
            try:
                self.conn.execute(f"MATCH (a:Entity {{name: '{src}'}}), (b:Entity {{name: '{tgt}'}}) MERGE (a)-[r:RelatedTo {{relationship: '{rel}'}}]->(b)")
            except Exception as e:
                print(f"Error adding relationship {src}->{tgt}: {e}")

    def query(self, cypher_query):
        """Executes a Cypher query and returns the results."""
        result = self.conn.execute(cypher_query)
        rows = []
        while result.has_next():
            rows.append(result.get_next())
        return rows

    def get_neighbors(self, entity_name):
        """Gets all neighbors of an entity."""
        entity_name = entity_name.replace("'", "\\'")
        query = f"MATCH (e:Entity {{name: '{entity_name}'}})-[r]-(n) RETURN n.name, n.type, label(r), r.relationship"
        return self.query(query)

if __name__ == "__main__":
    db = GraphDB()
    print("GraphDB initialized.")
