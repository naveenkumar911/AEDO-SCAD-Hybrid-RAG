import os
import io
import fitz  # PyMuPDF
import numpy as np
import easyocr
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

class OCREngine:
    def __init__(self):
        # Initialize EasyOCR reader for English and Arabic
        # gpu=False ensures it works on all systems without CUDA issues
        print("Initializing OCR Engine (EasyOCR)...")
        self.reader = easyocr.Reader(['ar', 'en'], gpu=False)

    def process_pdf(self, pdf_path):
        """
        Processes a PDF with a hybrid approach:
        1. Try native text extraction first (PyMuPDF).
        2. If page has little/no text, fallback to EasyOCR.
        3. Supports English and Arabic.
        """
        results = []
        doc_name = os.path.basename(pdf_path)
        
        # Open PDF with PyMuPDF
        doc = fitz.open(pdf_path)
        
        for i, page in enumerate(doc):
            print(f"Processing {doc_name} - Page {i+1}...")
            
            # Step 1: Try native text extraction
            text = page.get_text().strip()
            
            # Step 2: Fallback to OCR if page seems to be a scan
            if len(text) < 50:  # Threshold for "scanned" page
                pix = page.get_pixmap(dpi=200)
                img_data = pix.tobytes("png")
                
                try:
                    # EasyOCR can take bytes, file path, or numpy array
                    ocr_results = self.reader.readtext(img_data)
                    # ocr_results is a list of [box, text, confidence]
                    extracted = [res[1] for res in ocr_results]
                    text = "\n".join(extracted)
                except Exception as e:
                    print(f"Error during OCR of page {i+1}: {e}")
                    text = ""
            
            results.append({
                "document_id": doc_name,
                "page_number": i + 1,
                "text": text
            })
            
        doc.close()
        return results

if __name__ == "__main__":
    # Test stub
    pass
