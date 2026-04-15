import os
import docx
import pandas as pd
from pptx import Presentation
from pdf2image import convert_from_path
from models import Document, ProcessedDocument


def handle_text(doc: Document) -> ProcessedDocument:
    with open(doc.file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return ProcessedDocument(original_doc=doc, needs_ocr=False, extracted_text=text)    

def handle_image(doc: Document) -> ProcessedDocument:
    return ProcessedDocument(original_doc=doc, needs_ocr=True, images_to_ocr=[doc.file_path])    

def handle_doc(doc: Document) -> ProcessedDocument:
    print(f"Extracting text from Word Document: {doc.file_path}")
    extracted_text = ""
    try:
        document = docx.Document(doc.file_path)
        full_text = []
        for para in document.paragraphs:
            if para.text.strip():
                full_text.append(para.text)
        extracted_text = '\n'.join(full_text) 
    except Exception as e:
        print(f"[ERROR] Failed to parse DOCX: {e}")

    return ProcessedDocument(
        original_doc=doc,
        needs_ocr=False,
        extracted_text=extracted_text 
    )

def handle_ppt(doc: Document) -> ProcessedDocument:
    print(f"Extracting text from PowerPoint: {doc.file_path}")
    extracted_text = ""
    try:
        prs = Presentation(doc.file_path)
        full_text = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    full_text.append(shape.text)
        extracted_text = '\n'.join(full_text) 
    except Exception as e:
        print(f"[ERROR] Failed to parse PPTX: {e}")

    return ProcessedDocument(
        original_doc=doc,
        needs_ocr=False,
        extracted_text=extracted_text
    )

def handle_excel(doc: Document) -> ProcessedDocument:
    
    print(f"Extracted data from Excel Spreadsheet: {doc.file_path}")
    extracted_text = ""
    try:
        dfs = pd.read_excel(doc.file_path, sheet_name=None)
        full_text = []
        for sheet_name, df in dfs.items():
            full_text.append(f"--- Sheet: {sheet_name} ---")
            full_text.append(df.to_csv(index=False))
        extracted_text = '\n'.join(full_text)
    except Exception as e:
        print(f"[ERROR] Failed to parse Excel: {e}")
        
    return ProcessedDocument(
        original_doc=doc,
        needs_ocr=False,
        extracted_text=extracted_text,
    )

def handle_code(doc: Document) -> ProcessedDocument:
    with open(doc.file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return ProcessedDocument(original_doc=doc, needs_ocr=False, extracted_text=text)

def handle_pdf(doc: Document) -> ProcessedDocument:
    print(f"Converting PDF to images: {doc.file_path}")
    output_dir = 'temp_pdf_pages'
    os.makedirs(output_dir, exist_ok=True)
    base_filename = os.path.splitext(os.path.basename(doc.file_path))[0]
    image_paths = []

    try:
        pages = convert_from_path(doc.file_path)
        for i, page in enumerate(pages):
            page_path = os.path.join(output_dir, f"{base_filename}_page_{i+1}.jpg")
            page.save(page_path, "JPEG")
            image_paths.append(page_path)
            print(f"Saved: {page_path}")
    except Exception as e:
        print(f"[ERROR] Failed to convert PDF: {e}")
        raise

    return ProcessedDocument(
        original_doc=doc,
        needs_ocr=True,
        images_to_ocr=image_paths
    )