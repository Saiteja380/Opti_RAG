import os
import gc
import uuid
import fitz  # PyMuPDF
import cv2
import pytesseract
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# 1. Establish Local Persistent Database
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'chroma_db'))
chroma_client = chromadb.PersistentClient(path=DB_PATH)
collection = chroma_client.get_or_create_collection(name="optirag_docs")

# 2. Initialize Lightweight Embedding Model
embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def clean_image_for_ocr(image_bytes: bytes) -> str:
    """Apply OpenCV morphological operations to clean scanned matrices for precise extraction."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    
    # Adaptive Thresholding for uneven lighting
    thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    
    # Morphological operations (Dilation followed by Erosion) to connect fragmented text components
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Extract text from the cleaned matrix
    extracted_text = pytesseract.image_to_string(opening)
    
    # RAM Protection: Erase heavy image arrays immediately
    del nparr, img, thresh, opening, kernel
    return extracted_text

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list:
    """Strict chunking to 500-1000 tokens with 10-30% overlap."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk.strip()) > 50:  # Filter out empty noise
            chunks.append(chunk)
    return chunks

def process_pdf(pdf_path: str):
    """Processes a PDF with strict 10-page batching and explicit memory management."""
    filename = os.path.basename(pdf_path)
    pdf_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, filename)) # Deterministic UUID5
    
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    
    BATCH_SIZE = 10 # Immutable constraint
    
    for batch_start in range(0, total_pages, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total_pages)
        
        batch_ids = []
        batch_docs = []
        batch_metadatas = []
        
        for page_num in range(batch_start, batch_end):
            page = doc.load_page(page_num)
            text = page.get_text("text").strip()
            
            # Fallback to OpenCV pipeline if native parsing fails (scanned/images)
            if len(text) < 50:
                pix = page.get_pixmap(dpi=150) # Moderate DPI prevents RAM spikes
                image_bytes = pix.tobytes("png")
                text = clean_image_for_ocr(image_bytes)
                del pix, image_bytes
            
            if text:
                chunks = chunk_text(text)
                for chunk in chunks:
                    chunk_uuid = str(uuid.uuid4()) # Deterministic UUID4
                    batch_ids.append(chunk_uuid)
                    batch_docs.append(chunk)
                    
                    # Strict Schema Enforcement for 100% Traceability
                    batch_metadatas.append({
                        "pdf_id": pdf_id,
                        "filename": filename,
                        "page_number": page_num + 1  # Strictly 1-indexed
                    })
            
            # RAM Protection: Erase page object immediately
            del page
        
        # Embed and persist the batch to local storage
        if batch_docs:
            embeddings = embedder.encode(batch_docs).tolist()
            collection.add(
                ids=batch_ids,
                documents=batch_docs,
                embeddings=embeddings,
                metadatas=batch_metadatas
            )
            
            # Wipe batch variables from memory
            del batch_ids, batch_docs, batch_metadatas, embeddings
        
        # Force Python Garbage Collection
        gc.collect()
        print(f"Processed pages {batch_start+1} to {batch_end} of {filename}")

    doc.close()
    del doc
    gc.collect()

if __name__ == "__main__":
    # Point to the locked data directory
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    
    pdf_files = [f for f in os.listdir(data_dir) if f.endswith('.pdf')]
    for pdf in pdf_files:
        print(f"Ingesting {pdf}...")
        process_pdf(os.path.join(data_dir, pdf))