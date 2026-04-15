import os
from datetime import datetime
from dotenv import load_dotenv


load_dotenv()

import torch
from logger_setup import get_system_logger
from utils import generate_dynamic_identity
from ingestion import DataIngestor
from extractor import DataExtractor
from vector_engine import VectorEngine
from graph_engine import GraphEngine
import threading

terminal_lock = threading.Lock()
logger = get_system_logger('Pipeline')

class DocumentPipeline:
    def __init__(self):
        print(" Initializing Pipeline...")

        logger.info('Initializing Pipeline components...')

        self.ingestor = DataIngestor()
        self.extractor = DataExtractor()
        self.vector_db = VectorEngine()

        neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        neo4j_user = os.getenv("NEO4J_USER", "neo4j")
        neo4j_pass = os.getenv("NEO4J_PASSWORD")

        if not neo4j_pass:

            logger.warning('Neo4j password not found in .env file!')

        self.graph_db = GraphEngine(uri=neo4j_uri, user=neo4j_user, password=neo4j_pass)
    
    def ocr_fallback(self, filepath: str) -> dict:
        
        """Handles manual tagging when OCR fails, dynamically asking fields based on doc type."""
        
        with terminal_lock:

            filename = os.path.basename(filepath)
            print(f"\n[WARNING] OCR Brutally Failed for: {filename}")
            print("--- Initiating Manual Tagging ---")

            print("Categories: [1] Government Doc | [2] Academic Notes | [3] Financial | [4] Other")
            cat_choice = input("Select Category (1-4) or type name: ").strip().lower()

            tags = {
                'Date_Tagged': datetime.now().strftime('%Y-%m-%d')
            }


            # Normalize variants
            if cat_choice in ['1', 'government doc', 'government document', 'gov']:
                tags['Category'] = "Government Document"
                tags['Document_Type'] = input("Specific Type (e.g., Aadhaar, PAN, Passport): ").strip().title()
                tags['Internal_Classification'] = "government_id"

            elif cat_choice in ['2', 'academic notes', 'notes', 'academic']:
                tags['Category'] = "Academic Notes"
                tags['Document_Type'] = input("Specific Type (e.g., Class Note, Tutorial, Assignment): ").strip().title()
                tags['Subject'] = input("What is the Subject? (e.g., DAA, Math): ").strip()
                tags['Internal_Classification'] = "lecture_notes"

            elif cat_choice in ['3', 'financial', 'receipt']:
                tags['Category'] = "Financial Record"
                tags['Document_Type'] = input("Specific Type (e.g., Receipt, Invoice, Bank Statement): ").strip().title()
                tags['Internal_Classification'] = "financial"

            else:
                tags['Category'] = "General"
                tags['Document_Type'] = input("Specify Document Type: ").strip().title()
                tags['Internal_Classification'] = "general"

    
            additional_info = input("Any additional info/tags? (Press Enter to skip): ").strip()
            if additional_info:
                tags['Additional_Info'] = additional_info

            print(f"--- Tagging Complete for {filename} ---\n")
            return tags
    
    def process_file(self, file_path: str, doc_id: str, frontend_profile: dict = None, save_to_db: bool = True, allow_manual_tagging: bool = True):
        
        logger.info(f"--- STARTING PIPELINE FOR: {file_path} ---")

        if frontend_profile is None:
            frontend_profile = {}

        print(f"\n--- STARTING PIPELINE FOR: {file_path} ---")

        processed_doc = self.ingestor.load(file_path)
        print(f"Ingested successfully. Needs OCR: {processed_doc.needs_ocr}")

        extracted_data = self.extractor.process(processed_doc)
        
        # ocr fallback
        if len(extracted_data.cleaned_text.strip()) < 50 and allow_manual_tagging:

            manual_tags = self.ocr_fallback(file_path)
            extracted_data.classification = manual_tags.pop('Internal_Classification')
            extracted_data.manual_tags = manual_tags

        else:
            print(f"Extraction complete. Document classified as: '{extracted_data.classification}'")

        manual_tags = extracted_data.manual_tags or {}
        doc_type_tag = manual_tags.get('Type', '').lower()
        classification = extracted_data.classification.lower()

        identity_triggers = [
            'government_id', 'passport', 'aadhar',
            'resume', 'cv', 'driving_license', 'student_id'
        ]

        ALL_TEXT = f"{file_path} {doc_type_tag} {classification}".lower()

        is_identity_doc = any(trigger in ALL_TEXT for trigger in identity_triggers)

        if is_identity_doc:
            logger.info(f"Identity Document Detected ({classification}). Injecting Dynamic Profile...")

            dynamic_profile = generate_dynamic_identity(frontend_profile)

            if not extracted_data.manual_tags:
                extracted_data.manual_tags = {}

            extracted_data.manual_tags["User_Profile_Context"] = dynamic_profile

        print(f"Extraction complete. Final Classification: '{extracted_data.classification}'")
        
        

        if extracted_data.entities:
            print(f"Entities found: {extracted_data.entities}")

        if save_to_db:
            print("Saving to Databases...")
            self.vector_db.ingest_document(extracted_data, doc_id)

            if hasattr(self, 'graph_db'):
                self.graph_db.ingest_structured_data(doc_id, extracted_data)

        else:
            print("Skipping DB save (handled by batch processor).")

        if processed_doc.needs_ocr and processed_doc.images_to_ocr:
            print("Sweeping up temporary files...")
            for img_path in processed_doc.images_to_ocr:
                if "temp_pdf_pages" in img_path and os.path.exists(img_path):
                    os.remove(img_path)

        return extracted_data
    
if __name__ == "__main__":
    pipeline = DocumentPipeline()
    
    test_image = os.path.join("test_images", "N8 029.jpg")
    
    if os.path.exists(test_image):
        final_data = pipeline.process_file(
            test_image,
            doc_id="doc_N8_029",
            frontend_profile={}
        )
        
        print("\nTesting Search Engine...")
        results = pipeline.vector_db.search("What is the CGPA?", top_k=5)
        for res in results:
            print(f"- [Score: {res['score']}] Text: {res['text']}")
    else:
        print(f"Test image not found at {test_image}")