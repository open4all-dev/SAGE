"""S.A.G.E. — strict, citation-grounded retrieval over the Bhagavad Gita and Yoga Sutras."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sage.config import Settings, get_settings

if TYPE_CHECKING:  # pragma: no cover
    from sage.pipeline import SagePipeline

__all__ = ["SagePipeline", "Settings", "get_settings", "__version__"]
__version__ = "2.0.0"


def __getattr__(name: str) -> Any:  # pragma: no cover - trivial indirection
    if name == "SagePipeline":
        from sage.pipeline import SagePipeline

        return SagePipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
