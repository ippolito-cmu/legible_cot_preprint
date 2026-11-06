"""
fonts.py: Register the figure fonts (Volkhov titles, Ubuntu Mono labels) from LEGIVAL_FONT_DIR with matplotlib.
"""

import logging
from pathlib import Path

from matplotlib import font_manager as fm

from analysis import paths as P

logger = logging.getLogger(__name__)


def register_fonts() -> tuple:
    """Register every .ttf under LEGIVAL_FONT_DIR (if set) and return (title_family, mono_family)."""
    if P.FONT_DIR:
        for path in Path(P.FONT_DIR).rglob('*.ttf'):
            fm.fontManager.addfont(str(path))
    else:
        logger.warning('LEGIVAL_FONT_DIR not set: figures fall back to default fonts (layout may differ from the paper)')
    return 'Volkhov', 'Ubuntu Mono'
