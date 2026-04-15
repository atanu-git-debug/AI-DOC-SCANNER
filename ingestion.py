import os
from models import Document, ProcessedDocument
from config import EXTENSION_MAP

class DataIngestor:
    def load(self, file_path: str) -> ProcessedDocument:
        """Reads the file and routes it to the correct handler based on config.py"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        _, ext = os.path.splitext(file_path)
        ext = ext.lower()

        config = EXTENSION_MAP.get(ext)
        if not config:
            raise ValueError(f"Unsupported file type: {ext}")
        
        doc = Document(file_path=file_path, file_type=ext)
        
        if config.handler:
            return config.handler(doc)
        else:
            raise NotImplementedError(f"No Handler assigned for {ext}")
        