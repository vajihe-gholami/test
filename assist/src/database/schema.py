"""Pydantic models for `company_knowledge` metadata validation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, field_validator


class CompanyKnowledgeMetadata(BaseModel):
    """Validated metadata for hybrid structured/unstructured chunks.

    Values are normalized for ChromaDB, which accepts scalar types only on
    metadata fields. Optional fields may be omitted so sparse records (for
    example email without a CRM id) remain valid.

    Attributes:
        source_type: Origin of the chunk (for example ``"email"``, ``"doc"``,
            ``"crm"``).
        customer_id: Optional CRM or tenant identifier.
        timestamp: When the record was ingested or authored; stored as ISO-8601
            in the vector store.
        file_path: Local path or logical URI used for grounded citations.
    """

    source_type: str = Field(
        ...,
        description='Logical source category: "email", "doc", "crm", etc.',
        min_length=1,
    )
    customer_id: str | None = Field(
        default=None,
        description="Customer or account identifier when available.",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp associated with the chunk.",
    )
    file_path: str = Field(
        ...,
        description="Path or identifier for source citations.",
        min_length=1,
    )

    @field_validator("customer_id", mode="before")
    @classmethod
    def _coerce_customer_id(cls, value: Any) -> str | None:
        """Allow numeric CRM ids while keeping Chroma-friendly string storage."""
        if value is None:
            return None
        if isinstance(value, bool):
            raise TypeError("customer_id must not be a boolean.")
        return str(value)

    def to_chroma_metadata(self) -> dict[str, str | int | float | bool]:
        """Serialize to a flat dict suitable for ChromaDB metadata.

        Returns:
            Mapping with JSON-native scalars only. ``datetime`` is converted to
            an ISO-8601 string. Keys with value ``None`` are dropped so callers
            may rely on sparse metadata.
        """
        payload = self.model_dump(mode="json", exclude_none=True)
        # model_dump(mode="json") already emits ISO strings for datetime.
        return {str(k): _ensure_chroma_value(v) for k, v in payload.items()}


def _ensure_chroma_value(value: Any) -> str | int | float | bool:
    """Restrict metadata values to Chroma-supported types."""
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
