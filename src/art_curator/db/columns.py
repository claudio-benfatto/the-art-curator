"""What every schema's ORM models share: constraint naming, column types and the column helpers.

The core's models (`db/models.py`) and a pipeline's working tables (`pipelines/graf/models.py`)
both build on these, so a constraint is named one way in either schema and a timestamp is always
`timestamptz`. Nothing here names a table: a pipeline may import this module without reaching the
core's tables, which only `ingest/load.py` writes (ADR 0004).
"""

from datetime import datetime

from sqlalchemy import DateTime, Text, func, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

# Every embedding is this long whichever candidate made it, so one pgvector column holds either
# and the A/B compares like with like. Titan V2 offers 256/512/1024, Cohere v4 256 to 1536.
EMBED_DIMENSIONS = 1024

# An embedding, the model that made it and the hash of the text it was made from: all three or
# none.
EMBED_MARKER = (
    "(embedding IS NULL) = (embed_model IS NULL) AND (embedding IS NULL) = (embedded_hash IS NULL)"
)

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}
TYPE_ANNOTATIONS = {datetime: DateTime(timezone=True), str: Text}


def one_of(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def all_of(column: str, values: tuple[str, ...]) -> str:
    """Every element of the array `column` is one of `values`."""
    return f"{column} <@ ARRAY[" + ", ".join(f"'{v}'" for v in values) + "]::text[]"


def set_on_insert() -> Mapped[datetime]:
    return mapped_column(server_default=func.now())


def set_on_change() -> Mapped[datetime]:
    return mapped_column(server_default=func.now(), onupdate=func.now())


def text_array() -> Mapped[list[str]]:
    return mapped_column(ARRAY(Text), server_default=text("'{}'"))
