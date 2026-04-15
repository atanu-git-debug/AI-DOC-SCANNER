from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime

@dataclass
class FileTypeConfig:
    kind: str
    handler: Callable | None = None




@dataclass
class Document:
    """The Raw input document."""
    file_path: str
    file_type: str
    content: Optional[bytes] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProcessedDocument:
    """The Document after initial processing (e.g., PDF to images, or pure text extraction)."""
    original_doc: Document
    needs_ocr: bool
    extracted_text: Optional[str] = None
    images_to_ocr: List[str] = field(default_factory=list)


@dataclass
class ExtractedData:
    """The final structured data after all processing."""
    raw_text: str
    cleaned_text: str
    classification: str
    sub_classification: str
    entities: Dict[str, Any] = field(default_factory=dict)
    form_fields: Optional[List[Dict]] = None
    manual_tags: Dict[str, str] = field(default_factory=dict)
    processed_at: str = field(default_factory=lambda: datetime.now().isoformat())