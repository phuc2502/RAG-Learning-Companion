import logging
from typing import Optional, Any
from qdrant_client.http import models

logger = logging.getLogger("RAG.Filters")


def build_qdrant_filter(
    file_name: Optional[str] = None,
    page_start: Optional[int] = None,
    page_end: Optional[int] = None
) -> Optional[models.Filter]:
    """
    Builds a Qdrant filter condition based on metadata constraints.
    Supports file name filtering and page range filtering.
    """
    must_conditions = []

    # 1. Exact match on source file name
    if file_name:
        logger.info(f"Adding filter condition: source_file == '{file_name}'")
        must_conditions.append(
            models.FieldCondition(
                key="source_file",
                match=models.MatchValue(value=file_name)
            )
        )

    # 2. Range query on page number
    if page_start is not None or page_end is not None:
        range_condition = {}
        if page_start is not None:
            logger.info(f"Adding filter condition: page_number >= {page_start}")
            range_condition["gte"] = page_start
        if page_end is not None:
            logger.info(f"Adding filter condition: page_number <= {page_end}")
            range_condition["lte"] = page_end
            
        must_conditions.append(
            models.FieldCondition(
                key="page_number",
                range=models.Range(**range_condition)
            )
        )

    if not must_conditions:
        return None

    return models.Filter(must=must_conditions)
