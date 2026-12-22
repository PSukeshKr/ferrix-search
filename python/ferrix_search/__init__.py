"""Zero-dependency Rust hybrid search engine with Python bindings."""

from ferrix_search._core import FerrixEngine, cpu_has_avx2_fma
from ferrix_search.config import Settings

__all__ = ["FerrixEngine", "Settings", "cpu_has_avx2_fma"]
__version__ = "0.1.0"
