import pymupdf
import pytesseract
from PIL import Image
import io
import json

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

class DocumentProcessor:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        self.doc = pymupdf.open(pdf_path)

    def extract_multimodal_data(self):
        chunks = []

        for page_idx in range(len(self.doc)):
            page = self.doc[page_idx]
            page_num = page_idx + 1

            # 1. Structural Tables + Visual Bounding Box Crop
            tabs = page.find_tables()
            for tab in tabs.tables:
                extracted = tab.extract()
                if extracted and len(extracted) > 1:
                    headers = [str(h) if h else "" for h in extracted[0]]
                    rows = [" | ".join(str(c) if c else "" for c in r) for r in extracted[1:]]
                    table_str = f"Table on Page {page_num}:\n| " + " | ".join(headers) + " |\n"
                    table_str += "| " + " | ".join(["---"] * len(headers)) + " |\n"
                    table_str += "\n".join([f"| {r} |" for r in rows])

                    # Crop table image visually
                    tab_rect = pymupdf.Rect(tab.bbox)
                    pix = page.get_pixmap(clip=tab_rect, dpi=150)
                    crop_bytes = pix.tobytes("png")

                    chunks.append({
                        "content": table_str,
                        "modality": "table",
                        "page": page_num,
                        "image_crop": crop_bytes
                    })

            # 2. Text Paragraphs + Visual Bounding Box Crop
            blocks = page.get_text("blocks")
            for b in blocks:
                text = b[4].strip()
                if len(text) > 40:
                    rect = pymupdf.Rect(b[0], b[1], b[2], b[3])
                    pix = page.get_pixmap(clip=rect, dpi=150)
                    crop_bytes = pix.tobytes("png")

                    chunks.append({
                        "content": text,
                        "modality": "text",
                        "page": page_num,
                        "image_crop": crop_bytes
                    })

            # 3. OCR Image Extraction
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                base_image = self.doc.extract_image(xref)
                image_bytes = base_image["image"]
                img = Image.open(io.BytesIO(image_bytes))

                ocr_text = pytesseract.image_to_string(img).strip()
                if len(ocr_text) > 25:
                    chunks.append({
                        "content": f"[Image/Chart OCR on Page {page_num}]: {ocr_text}",
                        "modality": "image",
                        "page": page_num,
                        "image_crop": image_bytes
                    })

        self.doc.close()
        return chunks