import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename = Column(String(255), nullable=False)
    pdf_bytes = Column(LargeBinary, nullable=False)
    status = Column(String(32), default="queued")  # queued | processing | completed | failed
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    assets = relationship("ImageAsset", back_populates="document", cascade="all, delete-orphan")
    elements = relationship("DocumentElement", back_populates="document", cascade="all, delete-orphan")


class ImageAsset(Base):
    __tablename__ = "image_assets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    page_number = Column(Integer, nullable=False)
    asset_type = Column(String(32), nullable=False)  # "full_page" | "diagram"
    mime_type = Column(String(64), default="image/png")
    image_bytes = Column(LargeBinary, nullable=False)

    document = relationship("Document", back_populates="assets")


class DocumentElement(Base):
    __tablename__ = "document_elements"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    qdrant_point_id = Column(String(64), unique=True, nullable=False)
    page_number = Column(Integer, nullable=False)
    element_type = Column(String(32), nullable=False)  # "text" | "table" | "diagram" | "page_visual"
    content = Column(Text, nullable=False)
    raw_table_json = Column(JSONB, nullable=True)
    bbox = Column(JSONB, nullable=True)
    image_asset_id = Column(UUID(as_uuid=True), ForeignKey("image_assets.id", ondelete="SET NULL"), nullable=True)

    document = relationship("Document", back_populates="elements")


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    summary = Column(JSONB, nullable=False)
    results = Column(JSONB, nullable=False)


class EmbeddingCache(Base):
    """Persistent content-addressed cache for text embeddings."""

    __tablename__ = "embedding_cache"

    content_hash = Column(String(64), primary_key=True)
    vector = Column(JSONB, nullable=False)
