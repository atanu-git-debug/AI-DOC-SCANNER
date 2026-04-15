"""
Enhanced OCR Engine for FUNSD with Form Field Detection.
Drop-in replacement for ocr_engine.py with:
- Confidence filtering for noisy text
- Form field detection
- Bbox post-processing
- Structured output

Usage:
    from ocr_engine_enhanced import extract_text_with_filtering, process_document_funsd
    
    result = extract_text_with_filtering("form.jpg", confidence_threshold=0.5)
    document = process_document_funsd("form.jpg")
"""

import numpy as np
import logging
from paddleocr import PaddleOCR
from form_parser import FormFieldParser
import threading
from utils import clean_text, average_confidence
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_ocr_lock = threading.Lock()

# Initialize OCR engine with FUNSD-optimized settings
ocr = PaddleOCR(
    use_angle_cls=True,
    lang='en',
    use_gpu=False,
    show_log=False,
    # FUNSD-specific tuning:
    det_db_thresh=0.3,         # Lower threshold for detecting faint/noisy text
    det_db_box_thresh=0.5,     # Filter low-confidence bbox predictions
    det_db_unclip_ratio=1.6,   # Expand boxes slightly (forms have tight spacing)
    rec_batch_num=8,            # Batch processing for speed
    rec_drop_score=0.3,         # Drop very low confidence predictions
)


def extract_text_with_filtering(
    image_path: str,
    confidence_threshold: float = 0.5,
    min_text_length: int = 1
) -> Dict:
    """
    Extract text from image with confidence filtering.
    
    Args:
        image_path: Path to document image
        confidence_threshold: Only keep detections above this confidence (0.0-1.0)
        min_text_length: Minimum character length to keep
    
    Returns:
        Dict with keys:
        - 'lines': List[str] - filtered text lines
        - 'confidences': List[float] - confidence scores
        - 'bboxes': List[List[Tuple]] - bounding boxes
        - 'avg_confidence': float - average confidence
        - 'num_total': int - total detections before filtering
        - 'num_filtered': int - number of low-confidence detections removed
    """
    
    logger.info(f"Extracting text from {image_path} (threshold: {confidence_threshold})")
    
    with _ocr_lock:
    # Run PaddleOCR
        result = ocr.ocr(image_path, cls=True)
    
    filtered_lines = []
    filtered_confs = []
    filtered_bboxes = []
    num_total = 0
    num_filtered_out = 0
    
    if result and result[0]:
        num_total = len(result[0])
        
        for detection in result[0]:
            bbox = detection[0]
            text = detection[1][0].strip()
            conf = detection[1][1]
            
            # Apply filters
            if conf >= confidence_threshold and len(text) >= min_text_length:
                filtered_lines.append(text)
                filtered_confs.append(conf)
                filtered_bboxes.append(bbox)
            else:
                num_filtered_out += 1
                if len(text) >= min_text_length:
                    logger.debug(f"Filtered (low conf {conf:.2f}): {text}")
    
    avg_conf = np.mean(filtered_confs) if filtered_confs else 0.0
    
    result_dict = {
        'lines': filtered_lines,
        'confidences': filtered_confs,
        'bboxes': filtered_bboxes,
        'avg_confidence': float(avg_conf),
        'num_total': num_total,
        'num_filtered': num_filtered_out,
    }
    
    logger.info(f"Extracted {len(filtered_lines)}/{num_total} detections "
                f"(filtered {num_filtered_out}, avg conf: {avg_conf:.3f})")
    
    return result_dict


def postprocess_bboxes(bboxes: List[List[Tuple]], image_width: int, image_height: int) -> List[List[Tuple]]:
    """
    Post-process bounding boxes for invalid/overlapping detections.
    
    Args:
        bboxes: List of bboxes (4 corner points each)
        image_width: Image width for boundary clipping
        image_height: Image height for boundary clipping
    
    Returns:
        Cleaned bboxes
    """
    cleaned = []
    
    for bbox in bboxes:
        # Ensure all points are within image bounds
        clipped_bbox = []
        for point in bbox:
            x = np.clip(point[0], 0, image_width)
            y = np.clip(point[1], 0, image_height)
            clipped_bbox.append((x, y))
        
        # Check if bbox has valid area
        xs = [p[0] for p in clipped_bbox]
        ys = [p[1] for p in clipped_bbox]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        
        if width > 2 and height > 2:  # Minimum 3x3 pixels
            cleaned.append(clipped_bbox)
    
    return cleaned


def process_document(image_path: str) -> Dict:
    """
    Main reusable OCR pipeline (backward compatible).
    Uses generic text extraction.
    """
    logger.info(f"Processing document: {image_path}")
    
    raw_result = extract_text_with_filtering(image_path, confidence_threshold=0.5)
    cleaned = clean_text(raw_result["lines"])
    
    return {
        "text": cleaned,
        "lines": raw_result["lines"],
        "confidence": raw_result['avg_confidence'],
        "num_detections": raw_result['num_total'],
        "num_filtered": raw_result['num_filtered'],
    }


def process_document_funsd(image_path: str, confidence_threshold: float = 0.5) -> Dict:
    """
    Enhanced OCR pipeline for FUNSD documents with form field detection.
    
    Args:
        image_path: Path to form document
        confidence_threshold: Only keep high-confidence detections
    
    Returns:
        Dict with keys:
        - 'text': Cleaned concatenated text
        - 'lines': Individual extracted lines
        - 'form_fields': List of detected form fields
        - 'structured_data': Key-value pairs extracted from fields
        - 'avg_confidence': Overall confidence score
        - 'metadata': Processing metadata
    """
    
    logger.info(f"Processing FUNSD document: {image_path}")
    
    # Step 1: Extract text with filtering
    ocr_result = extract_text_with_filtering(image_path, confidence_threshold=confidence_threshold)
    
    # Step 2: Parse form fields
    form_parser = FormFieldParser()
    form_fields = form_parser.parse_fields(ocr_result)
    
    # Step 3: Extract structured data
    structured_data = form_parser.extract_structured_data(form_fields)
    
    # Step 4: Concatenate cleaned text
    cleaned_text = clean_text(ocr_result["lines"])
    
    return {
        'text': cleaned_text,
        'lines': ocr_result['lines'],
        'form_fields': form_fields,
        'structured_data': structured_data,
        'avg_confidence': ocr_result['avg_confidence'],
        'metadata': {
            'num_total_detections': ocr_result['num_total'],
            'num_filtered_out': ocr_result['num_filtered'],
            'num_form_fields': len(form_fields),
            'image_path': image_path,
        }
    }


def extract_form_chunks_for_embedding(form_fields: List[Dict]) -> List[str]:
    """
    Convert form fields into chunks optimized for embedding.
    Each chunk is a field with its label and value.
    """
    chunks = []
    
    for field in form_fields:
        label = field['label']
        value = field['value']
        ftype = field['type']
        
        if value:
            chunk = f"Form Field [{ftype}] {label}: {value}"
        else:
            chunk = f"Form Field [{ftype}] {label}"
        
        chunks.append(chunk)
    
    return chunks


def batch_process_funsd(image_paths: List[str]) -> List[Dict]:
    """
    Process multiple FUNSD documents.
    
    Args:
        image_paths: List of image file paths
    
    Returns:
        List of processing results
    """
    results = []
    
    for i, path in enumerate(image_paths):
        try:
            result = process_document_funsd(path)
            results.append(result)
            logger.info(f"({i+1}/{len(image_paths)}) Processed: {path}")
        except Exception as e:
            logger.error(f"Failed to process {path}: {e}")
            results.append({'error': str(e), 'image_path': path})
    
    return results


# Backward compatibility: keep old function signature
def extract_text(image_path):
    """
    Legacy function for backward compatibility.
    Uses generic extraction.
    """
    result = extract_text_with_filtering(image_path, confidence_threshold=0.5)
    return {
        'lines': result['lines'],
        'confidences': average_confidence(result['confidences'])
    }


if __name__ == "__main__":
    import os
    
    # Test on sample FUNSD image
    test_image = os.path.join("test_images", "form_sample.jpg")
    
    if os.path.exists(test_image):
        print("\n=== FUNSD OCR Test ===\n")
        
        # Generic extraction
        result_generic = process_document(test_image)
        print(f"Generic Extraction:")
        print(f"  Confidence: {result_generic['confidence']:.3f}")
        print(f"  Detections: {result_generic['num_detections']} (filtered: {result_generic['num_filtered']})")
        print(f"  Text preview: {result_generic['text'][:100]}...")
        
        # FUNSD-specific extraction
        result_funsd = process_document_funsd(test_image)
        print(f"\nFUNSD-Aware Extraction:")
        print(f"  Confidence: {result_funsd['avg_confidence']:.3f}")
        print(f"  Form fields detected: {len(result_funsd['form_fields'])}")
        
        for field in result_funsd['form_fields'][:5]:  # Show first 5
            print(f"    [{field['type']}] {field['label']}: {field['value']}")
        
        print(f"\n  Structured data: {result_funsd['structured_data']}")
    else:
        print(f"Test image not found: {test_image}")