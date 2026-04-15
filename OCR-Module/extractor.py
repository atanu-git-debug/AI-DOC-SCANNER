import os
import requests
import json
from ocr_engine import extract_text_with_filtering
from models import ProcessedDocument, ExtractedData
from utils import classify_document

class DataExtractor:
    def __init__(self):
        print("[SYSTEM] Initializing LLM-Assisted Extraction Pipeline...")
        self.active_lang = "en"

    def process(self, doc: ProcessedDocument, lang_code: str = 'en') -> ExtractedData:
        
        # Fallback for pure text files (code, txt, etc.)
        if not doc.needs_ocr:
            raw_text = doc.extracted_text or ""
        
            return ExtractedData(
                raw_text=raw_text, 
                cleaned_text=raw_text, 
                classification=classify_document(raw_text),
                sub_classification="",
                entities={}
            )
        
        if not doc.images_to_ocr:
        
            return ExtractedData(
                raw_text="",
                cleaned_text="",
                classification="unknown",
                entities={}
            )

        all_lines = []

        print(f"[EXTRACTING] Scraping text from {len(doc.images_to_ocr)} page(s) with PaddleOCR...")

        for page_num, image_path in enumerate(doc.images_to_ocr, start=1):
            print(f"  -> Page {page_num}/{len(doc.images_to_ocr)}: {image_path}")
            page_ocr = extract_text_with_filtering(image_path, confidence_threshold=0.3)
            all_lines.extend(page_ocr['lines'])
       
        messy_text = "\n".join(all_lines)
        
        doc_type = classify_document(messy_text)
        print(f"[SYSTEM] Detected Document Type: {doc_type}")
        
        if doc_type in ("fax_document", "form"):
            instructions = "Look for fields like DATE, FROM, CHARGEBACK, RECIPIENT, COMPANY, FAX NO, and PHONE NO."
        elif doc_type in ("syllabus", "assignment_exam"):
            instructions = "Extract key details like COURSE CODE, COURSE NAME, INSTRUCTOR, DUE DATES, GRADING WEIGHTS, and ASSIGNMENT TITLES."
        elif doc_type == "code_snippet":
            instructions = "Extract the PROGRAMMING LANGUAGE, MAIN FUNCTIONS, VARIABLES, and a brief SUMMARY of what the code does."
        else:
            instructions = "Extract the MAIN TOPIC, KEY DEFINITIONS, IMPORTANT FORMULAS, and SUB-TOPICS into logical key-value pairs."
 
        learned_categories = ["Aadhaar", "Voter Card", "AI Notes", "Machine Learning Notes"] # (Pulled from Neo4j)

        prompt = f"""You are an advanced data extraction AI. 
        Look at the text and classify it into one of these known categories: {learned_categories}.
        If it doesn't fit any of them, create a new 1-2 word category name for it.
        ...
        """
 
        try:
            response = requests.post('http://127.0.0.1:11434/api/generate', json={
                'model': "phi3:latest",
                'prompt': prompt,
                'stream': False,
                'format': 'json'
            })
 
            response_text = response.json().get('response', '{}')
            structured_data = json.loads(response_text)
            print(f"[SUCCESS] Phi-3 Extracted: {json.dumps(structured_data, indent=2)}")
 
        except Exception as e:
            print(f"[ERROR] LLM Parsing failed: {e}")
            structured_data = {"raw_ocr_dump": messy_text}
 
        flat_text = " ".join([f"{k}: {v}" for k, v in structured_data.items() if isinstance(v, str)])
 
        return ExtractedData(
            raw_text=messy_text,
            cleaned_text=flat_text,
            classification=classify_document(flat_text),
            sub_classification="",
            entities=structured_data,
            form_fields=None
        )