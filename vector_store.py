import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import config

class VectorStoreManager:
    def __init__(self):
        self.model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatL2(self.dimension)
        self.metadata = []

    def build_index(self, chunks):
        self.metadata = chunks
        texts = [c["content"] for c in chunks]
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        self.index.add(np.array(embeddings, dtype=np.float32))

    def search(self, query: str, top_k: int = config.TOP_K):
        q_lower = query.lower()
        
        target_modality = None
        if any(term in q_lower for term in ["table", "data", "numeric", "number", "figure", "stat"]):
            target_modality = "table"
        elif any(term in q_lower for term in ["image", "chart", "ocr", "graph", "scan"]):
            target_modality = "image"

        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        
        search_k = top_k * 4 if target_modality else top_k
        distances, indices = self.index.search(np.array(q_emb, dtype=np.float32), search_k)

        results = []
        for idx in indices[0]:
            if idx != -1:
                chunk = self.metadata[idx]
                if target_modality and chunk["modality"] != target_modality:
                    continue
                results.append(chunk)
                if len(results) >= top_k:
                    break

        if not results:
            results = [self.metadata[idx] for idx in indices[0][:top_k] if idx != -1]

        return results