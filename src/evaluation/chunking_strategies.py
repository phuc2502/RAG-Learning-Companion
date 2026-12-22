import re
import numpy as np
import logging
from typing import List, Dict, Any

from src.llm import llm_client
from src.indexing import RecursiveCharacterTextSplitter

logger = logging.getLogger("RAG.Eval.Chunking")


def fixed_character_chunking(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """Splits text into fixed character lengths with simple overlap."""
    if not text.strip():
        return []
        
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += (chunk_size - overlap)
        
    return [c for c in chunks if c]


def token_based_chunking(text: str, chunk_size: int = 200, overlap: int = 40) -> List[str]:
    """
    Splits text based on word tokens (a standard lightweight substitute for tiktoken).
    """
    if not text.strip():
        return []
        
    tokens = text.split(" ")
    chunks = []
    
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_text = " ".join(tokens[start:end]).strip()
        chunks.append(chunk_text)
        start += (chunk_size - overlap)
        
    return [c for c in chunks if c]


def recursive_character_chunking(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """Wraps our custom RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text)


def semantic_chunking(text: str, similarity_threshold: float = 0.75) -> List[str]:
    """
    Performs advanced Semantic Chunking:
    1. Splits the text into individual sentences.
    2. Computes the embedding vector for each sentence.
    3. Calculates cosine similarity between adjacent sentences.
    4. Groups sentences together until the similarity drops below a threshold (gap),
       triggering a new chunk!
    """
    logger.info("Running advanced Semantic Chunking...")
    # Split text into sentences using simple regex
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if not sentences:
        return []
    if len(sentences) == 1:
        return sentences

    logger.info(f"Generating embeddings for {len(sentences)} individual sentences...")
    # Get embeddings for each sentence
    embeddings = []
    for s in sentences:
        embeddings.append(np.array(llm_client.generate_embedding(s)))

    # Calculate cosine similarities between adjacent sentences
    similarities = []
    for i in range(len(embeddings) - 1):
        vec1 = embeddings[i]
        vec2 = embeddings[i+1]
        
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 > 0 and norm2 > 0:
            similarity = np.dot(vec1, vec2) / (norm1 * norm2)
        else:
            similarity = 0.0
        similarities.append(similarity)

    # Group sentences based on similarity gaps
    chunks = []
    current_chunk = [sentences[0]]
    
    for i, sim in enumerate(similarities):
        # If the gap is too large (similarity drops below threshold), split!
        if sim < similarity_threshold:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentences[i+1]]
        else:
            current_chunk.append(sentences[i+1])
            
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    logger.info(f"Semantic chunking successfully split text into {len(chunks)} chunks.")
    return chunks
