from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
import tempfile
import os
import base64

from document_processor import DocumentProcessor
from vector_store import VectorStoreManager
from llm_qa import GroundedQA

app = FastAPI(title="Multimodal Document Intelligence API")

# Enable CORS for local web development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global in-memory storage for active session
session_state = {
    "vector_store": None,
    "qa_engine": GroundedQA(),
    "chunks": []
}

# Mount static folder for HTML, CSS, JS
os.makedirs("frontend", exist_ok=True)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/")
def serve_index():
    return FileResponse("frontend/index.html")

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        processor = DocumentProcessor(tmp_path)
        chunks = processor.extract_multimodal_data()
        
        # Build Vector Store
        vs = VectorStoreManager()
        vs.build_index(chunks)
        
        session_state["vector_store"] = vs
        session_state["chunks"] = chunks

        # Compute summary stats
        tables_count = sum(1 for c in chunks if c["modality"] == "table")
        images_count = sum(1 for c in chunks if c["modality"] == "image")
        text_count = sum(1 for c in chunks if c["modality"] == "text")

        return {
            "status": "success",
            "filename": file.filename,
            "total_chunks": len(chunks),
            "stats": {
                "text_blocks": text_count,
                "tables": tables_count,
                "images_ocr": images_count
            }
        }
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

@app.post("/api/query")
async def query_document(query: str = Form(...), persona: str = Form("Academic Tutor")):
    if not session_state["vector_store"]:
        return JSONResponse(status_code=400, content={"error": "Upload a document first."})

    retrieved = session_state["vector_store"].search(query, top_k=3)
    answer, citations = session_state["qa_engine"].generate_answer(query, retrieved, persona=persona)

    # Encode binary image crops into base64 for direct browser rendering
    formatted_citations = []
    for c in citations:
        img_b64 = None
        if c.get("image_crop"):
            img_b64 = "data:image/png;base64," + base64.b64encode(c["image_crop"]).decode("utf-8")
        formatted_citations.append({
            "page": c["page"],
            "modality": c["modality"],
            "snippet": c["snippet"],
            "image": img_b64
        })

    return {
        "answer": answer,
        "citations": formatted_citations
    }