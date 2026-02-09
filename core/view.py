"""
Compatibility module.

If urls.py imports `core.view`, re-export the real views from `core.views`.
"""

from .views import home, output, upload, tf

__all__ = ["home", "upload", "output", "tf"]
