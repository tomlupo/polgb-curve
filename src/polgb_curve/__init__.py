"""Polish government bond yield curve from public BondSpot fixings.

``PolishCurve`` is the entry: a data directory that fetches, fits and answers with yields.
``CurveHistory`` and ``Curve`` are what it answers with. The analytics (``returns``,
``termpremium``, ``tbsp``, ``floaters``, ``yieldcartography``) take a ``CurveHistory``.
"""
from .engine import MODELS, Curve
from .history import CurveHistory
from .polish_curve import FLOATER_MARGIN, Fit, PolishCurve

__version__ = '0.4.0'
__all__ = ['PolishCurve', 'CurveHistory', 'Curve', 'Fit', 'MODELS', 'FLOATER_MARGIN']
