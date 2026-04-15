import os
import concurrent.futures
from pipeline import DocumentPipeline
from logger_setup import get_system_logger
from config import EXTENSION_MAP

logger = get_system_logger("BatchBuilder")

def extract_single_file(file_path, doc_id, pipeline, frontend_profile):
    """Worker function to handle the heavy OCR and Preprocessing on a separate thread."""

    try:

        logger.info(f"[Worker] Extracting: {os.path.basename(file_path)}")
        extracted_data = pipeline.process_file(
            file_path, 
            doc_id,
            frontend_profile=frontend_profile, 
            save_to_db=False,
            allow_manual_tagging=True, # when using in web API
            )

        return doc_id, extracted_data

    except Exception as e:
        logger.error(f"[Worker] Failed to process {file_path}. Reason: {str(e)}", exc_info=True)
        
        return doc_id, None

def ingest_directory(directory="student_documents", max_threads=4, frontend_profile=None):
    """Scans a directory and processes files concurrently."""

    print(f"Scanning '{directory}' for Batch Processing...")

    if frontend_profile is None:
        frontend_profile = {}

    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created '{directory}' folder. Please put your PDFS, images, code, and Word files in there and run this again.")

        return 1
    

    files = [
        f for f in os.listdir(directory) 
        if os.path.isfile(os.path.join(directory, f))
        and os.path.splitext(f)[1].lower() in EXTENSION_MAP
    ]

    if not files:
        print(f"No files found in '{directory}'")
        return
    
    pipeline = DocumentPipeline()
    extracted_results = []

    print(f"\nPhase 1: Running {len(files)} files through OCR using {max_threads} threads...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_threads) as executor:
        future_to_file = {}

        for idx, filename in enumerate(files):
            file_path = os.path.join(directory, filename)
            safe_filename = filename.replace(" ", "_")
            doc_id = f"doc_{idx}_{safe_filename}"

            future = executor.submit(extract_single_file, file_path, doc_id, pipeline, frontend_profile)
            future_to_file[future] = filename

        for future in concurrent.futures.as_completed(future_to_file):
            doc_id, extracted_data = future.result()
            
            if extracted_data is not None: 
                extracted_results.append((doc_id, extracted_data))

    print(f"\nPhase 2: Saving {len(extracted_results)} documents to Vector and Graph databases...")

    for doc_id, extracted_data in extracted_results:
        if len(extracted_data.cleaned_text.strip()) < 50 and not extracted_data.manual_tags:
            manual_tags = pipeline.ocr_fallback(doc_id)
            extracted_data.classification = manual_tags.pop('Internal_Classification')
            extracted_data.manual_tags = manual_tags

        pipeline.vector_db.ingest_document(extracted_data, doc_id)

        if hasattr(pipeline, 'graph_db'):
            pipeline.graph_db.ingest_structured_data(doc_id, extracted_data)
    
    print("\nBatch Database Build Complete! You can now run chat.py")
    
if __name__ == "__main__":
    dummy_profile = {"name": "Dibyendu (Terminal)", "role": "Admin"}
    
    ingest_directory(max_threads=1, frontend_profile=dummy_profile)

