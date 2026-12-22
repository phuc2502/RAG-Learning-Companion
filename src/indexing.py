import uuid
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Any
from pypdf import PdfReader

from src.llm import llm_client
from src.store import vector_store
from src.schemas import ChunkMetadata

logger = logging.getLogger("RAG.Indexing")


class RecursiveCharacterTextSplitter:
    """A lightweight, high-quality recursive text splitter similar to LangChain's."""
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150, separators: List[str] = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]

    def split_text(self, text: str) -> List[str]:
        """Split text recursively using separators."""
        return self._split(text, self.separators)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        if not text.strip():
            return []
            
        # If text is small enough, return as single chunk
        if len(text) <= self.chunk_size:
            return [text.strip()]

        # Find the best separator
        separator = separators[-1]
        for sep in separators:
            if sep in text:
                separator = sep
                break

        # Split text by the separator
        splits = text.split(separator)
        chunks = []
        current_chunk = []
        current_len = 0

        for s in splits:
            s_len = len(s) + (len(separator) if current_chunk else 0)
            if current_len + s_len > self.chunk_size:
                if current_chunk:
                    chunks.append(separator.join(current_chunk))
                    # Handle overlap by finding how many previous items can fit
                    overlap_chunk = []
                    overlap_len = 0
                    for prev_s in reversed(current_chunk):
                        prev_len = len(prev_s) + (len(separator) if overlap_chunk else 0)
                        if overlap_len + prev_len <= self.chunk_overlap:
                            overlap_chunk.insert(0, prev_s)
                            overlap_len += prev_len
                        else:
                            break
                    current_chunk = overlap_chunk
                    current_len = overlap_len
                
                # If a single split is larger than chunk size, split it with next separator
                if len(s) > self.chunk_size:
                    sub_separators = separators[separators.index(separator) + 1:]
                    if sub_separators:
                        chunks.extend(self._split(s, sub_separators))
                    else:
                        chunks.append(s)
                else:
                    current_chunk.append(s)
                    current_len += len(s)
            else:
                current_chunk.append(s)
                current_len += s_len

        if current_chunk:
            chunks.append(separator.join(current_chunk))

        return [c.strip() for c in chunks if c.strip()]


def extract_pdf_content(file_path: Path) -> List[Dict[str, Any]]:
    """Extract pages and raw text from a PDF document."""
    logger.info(f"Extracting PDF text from: {file_path}")
    reader = PdfReader(file_path)
    pages_content = []
    
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages_content.append({
                "page_number": i + 1,
                "text": text
            })
            
    logger.info(f"Successfully extracted {len(pages_content)} pages with text content.")
    return pages_content


def generate_deterministic_id(file_name: str, page_number: int, chunk_index: int) -> str:
    """Generate a clean UUID based on file coordinates for idempotency."""
    unique_str = f"{file_name}_p{page_number}_c{chunk_index}"
    hash_object = hashlib.md5(unique_str.encode("utf-8"))
    return str(uuid.UUID(hash_object.hexdigest()))


def index_pdf_file(file_path: Path, chunk_size: int = 800, chunk_overlap: int = 150) -> int:
    """
    Complete indexing workflow for a PDF document.
    Reads, splits, embeds, and loads the data into Qdrant.
    """
    file_name = file_path.name
    
    # 1. Extract raw page content
    pages = extract_pdf_content(file_path)
    if not pages:
        logger.warning(f"No readable text found in PDF: {file_name}")
        return 0

    # 2. Chunk text page by page to retain accurate page associations
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    all_chunks = []
    
    for page in pages:
        page_num = page["page_number"]
        page_text = page["text"]
        
        page_chunks = splitter.split_text(page_text)
        for idx, chunk_text in enumerate(page_chunks):
            all_chunks.append({
                "text": chunk_text,
                "page_number": page_num,
                "temp_index": len(all_chunks)
            })

    total_chunks = len(all_chunks)
    logger.info(f"Document split into {total_chunks} total chunks.")

    # 3. Create Points with Embeddings and Payload
    points = []
    for idx, chunk in enumerate(all_chunks):
        chunk_text = chunk["text"]
        page_num = chunk["page_number"]
        
        # Generate embedding vector
        logger.info(f"Generating embedding for chunk {idx+1}/{total_chunks} (Page {page_num})...")
        vector = llm_client.generate_embedding(chunk_text)
        
        # Unique deterministic UUID
        point_id = generate_deterministic_id(file_name, page_num, idx)
        
        # Compile metadata payload
        payload = {
            "text": chunk_text,
            "source_file": file_name,
            "page_number": page_num,
            "chunk_index": idx,
            "total_chunks": total_chunks
        }
        
        points.append({
            "id": point_id,
            "vector": vector,
            "payload": payload
        })

    # 4. Upsert to Vector DB
    # We clear out existing chunks for this specific file name first to ensure no old fragments remain
    vector_store.delete_file_chunks(file_name)
    vector_store.upsert_chunks(points)
    
    logger.info(f"Successfully indexed file '{file_name}' with {total_chunks} chunks.")
    return total_chunks
