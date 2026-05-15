import os
import hashlib
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.ingestion.ocr_engine import OCREngine
from src.ingestion.graph_builder import GraphBuilder
from src.database.vector_db import VectorDB
from src.database.graph_db import GraphDB
from dotenv import load_dotenv

load_dotenv()

class IngestionProcessor:
    def __init__(self):
        self.ocr_engine = OCREngine()
        self.graph_builder = GraphBuilder()
        self.vector_db = VectorDB()
        self.graph_db = GraphDB()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )
        self.processed_docs_file = os.path.join("data", "processed_docs.txt")
        os.makedirs("data", exist_ok=True)

    def _get_doc_hash(self, pdf_path):
        """Generates a hash for the PDF file to prevent duplicate ingestion."""
        with open(pdf_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    def _is_processed(self, doc_hash):
        if not os.path.exists(self.processed_docs_file):
            return False
        with open(self.processed_docs_file, "r") as f:
            processed = f.read().splitlines()
        return doc_hash in processed

    def _mark_as_processed(self, doc_hash):
        with open(self.processed_docs_file, "a") as f:
            f.write(f"{doc_hash}\n")

    def process_document(self, pdf_path):
        doc_hash = self._get_doc_hash(pdf_path)
        doc_name = os.path.basename(pdf_path)
        
        if self._is_processed(doc_hash):
            print(f"Document {doc_name} already processed. Skipping.")
            return False

        print(f"Starting ingestion for {doc_name}...")
        
        # 1. OCR
        pages = self.ocr_engine.process_pdf(pdf_path)
        
        all_chunks = []
        for page in pages:
            text = page["text"]
            page_num = page["page_number"]
            
            # 2. Chunking
            chunks = self.text_splitter.split_text(text)
            
            for i, chunk_text in enumerate(chunks):
                chunk_id = f"{doc_name}_p{page_num}_c{i}"
                chunk_data = {
                    "chunk_id": chunk_id,
                    "document_id": doc_name,
                    "page_number": page_num,
                    "text": chunk_text
                }
                all_chunks.append(chunk_data)
                
                # 3. Graph Extraction (KG)
                print(f"Extracting graph data for chunk {chunk_id}...")
                triples = self.graph_builder.extract_triples(chunk_text)
                entities = [(e["name"], e["type"]) for e in triples.get("entities", [])]
                relationships = [(r["source"], r["target"], r["type"]) for r in triples.get("relationships", [])]
                
                self.graph_db.add_entities_and_relationships(
                    entities, 
                    relationships, 
                    (chunk_id, doc_name, page_num)
                )

        # 4. Vector Storage
        if all_chunks:
            print(f"Saving {len(all_chunks)} chunks to Vector DB...")
            self.vector_db.add_chunks(all_chunks)
        else:
            print(f"No text extracted from {doc_name}. Skipping storage.")
            return False
        
        self._mark_as_processed(doc_hash)
        print(f"Successfully ingested {doc_name}.")
        return True

if __name__ == "__main__":
    processor = IngestionProcessor()
    # List PDFs in folder and process them
    pdf_files = [f for f in os.listdir(".") if f.endswith(".pdf")]
    for pdf in pdf_files:
        processor.process_document(pdf)
