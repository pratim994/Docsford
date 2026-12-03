from __future__ import annotations
# this is deprecated from python 3.13 onwards but can still shave off milliseconds from latency by suspending type hints at runtime
# useful  till 2029 , by that time 3.13 won't be supported and hence no need of backwards compatibility.

from functools import lru_cache

from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np
from PIL import Image


class ClipEmbedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = _load_model(model_name)
        self.dimension = self.get_sentence_embedding_dimension()
        
    
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    
    
    def embed_images(self, paths: list[str])->np.ndarray:
        pil_images=[]
        
        for p in paths:
            with Image.open(p) as img:
                pil_images.append(img.convert("RGB").copy())
        
        return self._model.encode(pil_images, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)



@lru_cache(maxsize=2)
def _load_model(model_name: str)-> SentenceTransformer:
    return SentenceTransformer(model_name)