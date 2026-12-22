import logging
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse

from src.config import settings

logger = logging.getLogger("RAG.Store")


class QdrantStore:
    def __init__(self):
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        self.client = None
        self._init_client()

    def _init_client(self):
        """Initialize the Qdrant Client based on config settings, fallback to in-memory on failure."""
        try:
            if settings.QDRANT_MODE == "local":
                local_path = settings.QDRANT_LOCAL_PATH
                logger.info(f"Initializing local Qdrant at path: {local_path}")
                self.client = QdrantClient(path=local_path)
            else:
                logger.info(f"Connecting to Qdrant server at {settings.QDRANT_HOST}:{settings.QDRANT_PORT}")
                self.client = QdrantClient(
                    host=settings.QDRANT_HOST,
                    port=settings.QDRANT_PORT,
                    api_key=settings.QDRANT_API_KEY
                )
            # Perform a quick status check
            self.client.get_collections()
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant client: {e}. Falling back to IN-MEMORY mode.")
            self.client = QdrantClient(":memory:")

    def create_collection_if_not_exists(self, vector_size: int):
        """Create a new collection if it does not exist already, with the specified vector dimension."""
        try:
            collections = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in collections:
                logger.info(f"Creating Qdrant collection '{self.collection_name}' with vector size {vector_size}...")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE
                    )
                )
                logger.info(f"Collection '{self.collection_name}' created successfully.")
            else:
                logger.info(f"Qdrant collection '{self.collection_name}' already exists.")
        except Exception as e:
            logger.error(f"Error creating collection: {e}")

    def upsert_chunks(self, points: List[Dict[str, Any]]):
        """Upsert a list of document chunks into Qdrant."""
        if not points:
            logger.warning("Empty list of points provided for upsert.")
            return

        # Dynamically create collection based on the first vector dimension
        vector_size = len(points[0]["vector"])
        self.create_collection_if_not_exists(vector_size)

        qdrant_points = []
        for p in points:
            qdrant_points.append(
                models.PointStruct(
                    id=p["id"],
                    vector=p["vector"],
                    payload=p["payload"]
                )
            )

        try:
            logger.info(f"Upserting {len(qdrant_points)} points to '{self.collection_name}'...")
            self.client.upsert(
                collection_name=self.collection_name,
                points=qdrant_points
            )
            logger.info("Upsert completed successfully.")
        except Exception as e:
            logger.error(f"Upsert failed: {e}")
            raise e

    def search(self, vector: List[float], limit: int = 5, query_filter: Optional[models.Filter] = None) -> List[Dict[str, Any]]:
        """Search Qdrant collection for nearest neighbors."""
        try:
            # Check if collection exists
            collections = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in collections:
                logger.warning(f"Collection '{self.collection_name}' does not exist. Cannot search.")
                return []

            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=vector,
                limit=limit,
                query_filter=query_filter
            )

            hits = []
            for r in results:
                hits.append({
                    "id": r.id,
                    "score": r.score,
                    "payload": r.payload,
                    "text": r.payload.get("text", "") if r.payload else ""
                })
            return hits
        except Exception as e:
            logger.error(f"Qdrant search failed: {e}")
            return []

    def delete_file_chunks(self, file_name: str):
        """Delete all chunks belonging to a specific file name from Qdrant."""
        try:
            logger.info(f"Deleting chunks for file '{file_name}' from collection '{self.collection_name}'...")
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="source_file",
                                match=models.MatchValue(value=file_name)
                            )
                        ]
                    )
                )
            )
            logger.info(f"Chunks for '{file_name}' deleted.")
        except Exception as e:
            logger.error(f"Failed to delete chunks for '{file_name}': {e}")

    def list_indexed_files(self) -> List[str]:
        """List distinct file names that have been indexed in the database."""
        try:
            collections = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in collections:
                return []

            # We perform a scroll with no limit to find distinct values.
            # For a local lightweight database, we fetch standard records.
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=1000,
                with_payload=True,
                with_vectors=False
            )
            
            files = set()
            for r in records:
                if r.payload and "source_file" in r.payload:
                    files.add(r.payload["source_file"])
            return list(files)
        except Exception as e:
            logger.error(f"Failed to list indexed files: {e}")
            return []


# Singleton Vector Store Instance
vector_store = QdrantStore()
