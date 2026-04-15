import os
import re
import logging
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict

logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

try:
    from ocr_engine import extract_text

except ImportError: 

    print("[WARNING]!   could not import ocr_engine. using dummy text for testing.")
    def extract_text(img_path):
        return "This is a sample document containing notes of user"
    
class VectorEngine:
    def __init__(self, sentence_model="all-MiniLM-L6-v2", db_dir='vector_store'):
        
        print("[LOADING]   Embedding Model (all-MiniLM-L6-v2)...")
        
        self.model = SentenceTransformer(sentence_model)
        self.embedding_dim = self.model.get_embedding_dimension()

        self.db_dir = db_dir
        os.makedirs(self.db_dir, exist_ok=True)

        self.index_path = os.path.join(self.db_dir, "faiss_index.bin")
        self.meta_path = os.path.join(self.db_dir, "metadata.json")

        self.chunk_metadata = {}
        self.current_id = 0

        self.load_index()

    def save_index(self):
        """Persists the FAISS index and metadata to disk."""
        
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, 'w') as f:
            json.dump({'current_id': self.current_id, 'metadata': self.chunk_metadata}, f)
        print("[SUCCESS]!! FAISS index and metadata saved to disk.")
    
    def load_index(self):
        
        """Loads existing index if available, otherwise creates a new one."""
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            print("[LOADING] Found existing FAISS database. Loading from disk...")
            self.index = faiss.read_index(self.index_path)

            with open(self.meta_path, 'r') as f:
                data = json.load(f)
                self.current_id = data['current_id']

                self.chunk_metadata = {int(k): v for k, v in data['metadata'].items()}
        else:
            print("[INIT] Creating new FAISS index...")
            self.index = faiss.IndexFlatL2(self.embedding_dim)

    def clean_text(self, text):
        """Cleans the raw OCR text."""

        if not text:
            return ""
        
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def chunk_text(self, text, lines_per_chunk=15, overlap_lines=5):

        """Splits text into overlapping chunks"""
        if not text:
            return []
        
        lines = text.split('\n')
        chunks = []
        step_size = lines_per_chunk - overlap_lines

        for i in range(0, len(lines), step_size):
            chunk_lines = lines[i: i + lines_per_chunk]
            chunk = '\n'.join(chunk_lines)

            if chunk.strip():
                chunks.append(chunk)

            if i + lines_per_chunk >= len(lines):
                break

        return chunks

    def chunk_form_fields(self, form_fields: List[Dict]) -> List[str]:
        """Create chunks from form fields."""
        chunks = []
        
        for field in form_fields:
            label = field['label']
            value = field['value']
            ftype = field.get('type', 'generic')
            
            if value:
                chunk = f"[FORM:{ftype}] {label}: {value}"
            else:
                chunk = f"[FORM:{ftype}] {label}"
            
            chunks.append(chunk)
        
        return chunks

    def ingest_document(self, extracted_data, doc_id):
        print(f"\n Embedding Document: {doc_id} (Type: {extracted_data.classification})")
        
        form_fields = getattr(extracted_data, 'form_fields', None)
        
        if form_fields and len(form_fields) > 0:
            chunks = self.chunk_form_fields(form_fields)
            print(f"Split into {len(chunks)} form field chunks.")
        else:
            chunks = self.chunk_text(extracted_data.cleaned_text, lines_per_chunk=15, overlap_lines=5)
            print(f"Split into {len(chunks)} text chunks.")

        prefix = ""

        if getattr(extracted_data, 'manual_tags', None):
            tags = extracted_data.manual_tags

            tag_strings = [f"{key}: {value}" for key, value in tags.items()]
            prefix = "[METADATA]\n" + "\n".join(tag_strings) + "\n\n"

        prefix += f"[CLASSIFICATION] {extracted_data.classification}\n\n"

        if not chunks:
            chunks = [prefix + "No readable text found in document."]
        else:
            chunks = [prefix + chunk for chunk in chunks]
        
        print("Generating Vector Embeddings...")
        embeddings = self.model.encode(chunks)
        embeddings_np = np.array(embeddings).astype('float32')

        self.index.add(embeddings_np)

        for i, chunk in enumerate(chunks):
            self.chunk_metadata[self.current_id] = {
                'doc_id': doc_id,
                'chunk_index': i,
                'text': chunk,
                'classification': extracted_data.classification
            }

            self.current_id += 1

        self.save_index()
        print(f"[SUCCESS]!! Loaded {len(chunks)} vectors into FAISS Vector DB.")

    def search(self, query, top_k=5):
        
        """Retrieves the most relevant chunks for a query."""
        
        print(f"\nSearching DB for: '{query}'")

        if self.index.ntotal == 0:
            print("Database is empty!")
            return []
        
        query_vector = self.model.encode([query])
        query_np = np.array(query_vector).astype('float32')

        distances, indices = self.index.search(query_np, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1:
                result_data = self.chunk_metadata[idx]
                results.append({
                    "score": round(float(distances[0][i]), 4),
                    "text": result_data["text"],
                    "doc_id": result_data['doc_id'],
                })

        return results
    



# --TEST BLOCK--

# if __name__ == "__main__":
#     engine = VectorEngine()

#     test_image_path = os.path.join("test_images", "N8 029.jpg")
#     engine.ingest_document(image_path=test_image_path, doc_id='doc_n8_029')

#     test_query = "what is the CGPA or Python COnditionals?"
#     results = engine.search(test_query, top_k=2)

#     print("\n TOP RESULTS:")
#     for res in results:
#         print(f"- [Score: {res['score']}] TExt: {res['text']}")