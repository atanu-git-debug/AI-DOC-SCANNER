"""
Form Field Parser for FUNSD and structured documents.
Detects label-value pairs based on spatial proximity and text patterns.

Usage:
    from form_parser import FormFieldParser
    
    parser = FormFieldParser()
    form_fields = parser.parse_fields(ocr_result)
    # Returns: [{"label": "Name", "value": "John Doe", "type": "name", "confidence": 0.92}, ...]
"""

import re
import logging
from typing import List, Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FormFieldParser:
    """
    Detects and groups form fields into (label, value) pairs.
    
    Works by analyzing spatial proximity of detected text:
    - Fields on the same horizontal line are grouped
    - Values are expected to the right of labels
    - Field types are classified by keyword matching
    """
    
    def __init__(
        self,
        y_proximity_threshold: int = 30,
        x_proximity_threshold: int = 200,
        min_label_length: int = 2
    ):
        """
        Args:
            y_proximity_threshold: Pixels; texts within this distance are on same line
            x_proximity_threshold: Pixels; max distance between label and value (left to right)
            min_label_length: Minimum characters to consider text as label
        """
        self.y_prox = y_proximity_threshold
        self.x_prox = x_proximity_threshold
        self.min_label_len = min_label_length
        
        # Field type keywords for classification
        self.field_keywords = {
            'name': ['name', 'full name', 'given', 'surname', 'applicant', 'person'],
            'email': ['email', 'e-mail', 'mail', 'address mail'],
            'phone': ['phone', 'tel', 'telephone', 'mobile', 'cell', 'contact'],
            'date': ['date', 'born', 'dob', 'birth', 'created', 'updated'],
            'address': ['address', 'street', 'city', 'state', 'zip', 'postal'],
            'id': ['id', 'identification', 'passport', 'ssn', 'driver', 'license'],
            'amount': ['amount', 'total', 'price', 'cost', 'payment', 'fee'],
            'checkbox': ['checkbox', 'check', 'agree', 'consent', 'confirm'],
        }
    
    def parse_fields(self, ocr_result: Dict) -> List[Dict]:
        """
        Parse form fields from OCR output with bboxes.
        
        Args:
            ocr_result: Dict with keys:
                - 'lines': List[str] - extracted text lines
                - 'confidences': List[float] - OCR confidence per line
                - 'bboxes': List[List[Tuple]] - bounding boxes for each line
                           format: [[top-left, top-right, bottom-right, bottom-left], ...]
        
        Returns:
            List of dicts with keys:
            - 'label': field label text
            - 'value': field value text (may be empty)
            - 'confidence': min(label_conf, value_conf)
            - 'type': field type classification
            - 'bbox_label': label bounding box
            - 'bbox_value': value bounding box (if paired)
        """
        
        if not ocr_result.get('bboxes'):
            logger.warning("No bboxes in OCR result; returning empty fields")
            return []
        
        bboxes = ocr_result['bboxes']
        texts = ocr_result['lines']
        confs = ocr_result.get('confidences', [0.5] * len(texts))
        
        if len(bboxes) != len(texts):
            logger.warning(f"Bbox count ({len(bboxes)}) != text count ({len(texts)}); skipping")
            return []
        
        # Sort by vertical position (top to bottom), then horizontal (left to right)
        indices_sorted = self._sort_indices_by_position(bboxes)
        
        fields = []
        used_indices = set()
        
        for i in indices_sorted:
            if i in used_indices:
                continue
            
            current_text = texts[i].strip()
            
            # Skip if too short or not a valid label
            if len(current_text) < self.min_label_len:
                used_indices.add(i)
                continue
            
            current_bbox = bboxes[i]
            current_conf = confs[i]
            current_y = current_bbox[0][1]  # Top-left Y
            current_x_end = max(p[0] for p in current_bbox)  # Rightmost X
            
            # Try to find value to the right of label
            value_text = ""
            value_conf = current_conf
            value_bbox = None
            value_idx = None
            
            for j in indices_sorted:
                if j == i or j in used_indices:
                    continue
                
                candidate_text = texts[j].strip()
                candidate_bbox = bboxes[j]
                candidate_conf = confs[j]
                candidate_y = candidate_bbox[0][1]
                candidate_x_start = min(p[0] for p in candidate_bbox)
                
                # Horizontal and vertical distances
                y_dist = abs(candidate_y - current_y)
                x_dist = candidate_x_start - current_x_end
                
                # Same line AND to the right?
                if y_dist <= self.y_prox and 0 < x_dist <= self.x_prox:
                    value_text = candidate_text
                    value_conf = min(current_conf, candidate_conf)
                    value_bbox = candidate_bbox
                    value_idx = j
                    break
            
            # Mark indices as used
            used_indices.add(i)
            if value_idx is not None:
                used_indices.add(value_idx)
            
            # Classify field type
            field_type = self._classify_field(current_text)
            
            # Create field entry
            field = {
                'label': current_text,
                'value': value_text,
                'confidence': value_conf,
                'type': field_type,
                'bbox_label': current_bbox,
                'bbox_value': value_bbox,
            }
            
            fields.append(field)
            
            logger.debug(f"Detected field: {current_text} = {value_text} ({field_type})")
        
        logger.info(f"Parsed {len(fields)} form fields from OCR result")
        return fields
    
    def _sort_indices_by_position(self, bboxes: List[List[Tuple]]) -> List[int]:
        """Sort indices by vertical (Y) then horizontal (X) position."""
        return sorted(
            range(len(bboxes)),
            key=lambda i: (bboxes[i][0][1], bboxes[i][0][0])  # Top-left Y, then X
        )
    
    def _classify_field(self, label_text: str) -> str:
        """
        Classify field type based on label keywords.
        Returns most specific match or 'generic'.
        """
        label_lower = label_text.lower().strip().rstrip(':').strip()
        
        for field_type, keywords in self.field_keywords.items():
            for keyword in keywords:
                if keyword.lower() in label_lower:
                    return field_type
        
        return 'generic'
    
    def group_by_type(self, fields: List[Dict]) -> Dict[str, List[Dict]]:
        """Group parsed fields by their type."""
        grouped = {}
        for field in fields:
            ftype = field['type']
            if ftype not in grouped:
                grouped[ftype] = []
            grouped[ftype].append(field)
        return grouped
    
    def format_for_embedding(self, fields: List[Dict]) -> List[str]:
        """
        Format fields for embedding/vectorization.
        Each chunk represents one form field with context.
        """
        chunks = []
        
        for field in fields:
            label = field['label']
            value = field['value']
            ftype = field['type']
            
            if value:
                # Include both label and value with type info
                chunk = f"[{ftype.upper()}] {label}: {value}"
            else:
                # Label only
                chunk = f"[{ftype.upper()}] {label}"
            
            chunks.append(chunk)
        
        return chunks
    
    def extract_structured_data(self, fields: List[Dict]) -> Dict[str, any]:
        """
        Extract key information from parsed fields.
        Useful for further processing or validation.
        """
        structured = {
            'name': None,
            'email': None,
            'phone': None,
            'date': None,
            'address': None,
            'id': None,
            'other': {}
        }
        
        for field in fields:
            ftype = field['type']
            label = field['label']
            value = field['value']
            
            if ftype == 'name' and not structured['name']:
                structured['name'] = value
            elif ftype == 'email' and not structured['email']:
                structured['email'] = value
            elif ftype == 'phone' and not structured['phone']:
                structured['phone'] = value
            elif ftype == 'date' and not structured['date']:
                structured['date'] = value
            elif ftype == 'address' and not structured['address']:
                structured['address'] = value
            elif ftype == 'id' and not structured['id']:
                structured['id'] = value
            else:
                key = f"{label}".lower().replace(' ', '_')
                structured['other'][key] = value
        
        return structured


def batch_parse_documents(ocr_results: List[Dict]) -> List[List[Dict]]:
    """
    Parse form fields from multiple documents.
    
    Args:
        ocr_results: List of OCR result dicts
    
    Returns:
        List of field lists (one per document)
    """
    parser = FormFieldParser()
    results = []
    
    for i, ocr_result in enumerate(ocr_results):
        try:
            fields = parser.parse_fields(ocr_result)
            results.append(fields)
            logger.info(f"Document {i}: Parsed {len(fields)} fields")
        except Exception as e:
            logger.error(f"Failed to parse document {i}: {e}")
            results.append([])
    
    return results


if __name__ == "__main__":
    # Example usage
    parser = FormFieldParser()
    
    # Simulated OCR result with form fields
    ocr_result = {
        'lines': ['Name', 'John Doe', 'Email', 'john@example.com', 'Phone', '555-1234', 'Date', '2024-01-15'],
        'confidences': [0.95, 0.97, 0.96, 0.94, 0.95, 0.93, 0.96, 0.92],
        'bboxes': [
            [[10, 10], [60, 10], [60, 30], [10, 30]],      # Name
            [[80, 10], [200, 10], [200, 30], [80, 30]],    # John Doe
            [[10, 50], [70, 50], [70, 70], [10, 70]],      # Email
            [[80, 50], [280, 50], [280, 70], [80, 70]],    # john@example.com
            [[10, 90], [70, 90], [70, 110], [10, 110]],    # Phone
            [[80, 90], [180, 90], [180, 110], [80, 110]],  # 555-1234
            [[10, 130], [70, 130], [70, 150], [10, 150]],  # Date
            [[80, 130], [200, 130], [200, 150], [80, 150]],# 2024-01-15
        ]
    }
    
    # Parse fields
    fields = parser.parse_fields(ocr_result)
    
    print("Parsed Fields:")
    for field in fields:
        print(f"  {field['label']:15} = {field['value']:20} [{field['type']}] (conf: {field['confidence']:.2f})")
    
    # Extract structured data
    structured = parser.extract_structured_data(fields)
    print(f"\nStructured Data:")
    for key, value in structured.items():
        if value:
            print(f"  {key}: {value}")
    
    # Format for embedding
    chunks = parser.format_for_embedding(fields)
    print(f"\nChunks for Embedding:")
    for chunk in chunks:
        print(f"  - {chunk}")