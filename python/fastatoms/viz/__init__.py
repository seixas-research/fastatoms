# SPDX-License-Identifier: MIT
"""FastAtoms scientific visualization ecosystem (`fastatoms.viz`).

Provides:
- Zero-dependency self-contained HTML5 interactive 3D viewers (Jupyter-ready
  via `_repr_html_()` and exportable to standalone `.html` files):
  - :func:`show_modes` — interactive clickable phonon dispersion + animated 3D mode viewer
  - :func:`show_neb` — smooth Hermite MEP curve synchronized with a 3D reaction slider
  - :func:`show_structure` — interactive 3D crystal / molecule & magnetic spin-texture viewer
- Publication-ready 2D matplotlib plots (optional soft dependency):
  - :func:`plot_phonon_bands`, :func:`plot_electronic_bands`, :func:`plot_neb`,
    :func:`plot_md_dashboard`, :func:`plot_analysis`
"""

from .plots import (
    plot_analysis,
    plot_electronic_bands,
    plot_fes,
    plot_md_dashboard,
    plot_neb,
    plot_phonon_bands,
)
from .viewer import HtmlViewer, show_brillouin_zone, show_modes, show_neb, show_structure

__all__ = [
    "HtmlViewer",
    "show_brillouin_zone",
    "show_modes",
    "show_neb",
    "show_structure",
    "plot_phonon_bands",
    "plot_electronic_bands",
    "plot_fes",
    "plot_neb",
    "plot_md_dashboard",
    "plot_analysis",
]
