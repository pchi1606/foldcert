"""foldcert: metric-aware CV feasibility certificates.

Distinguish a repairable failed split from an impossible design.
"""

from .core import (
    Certificate,
    Diagnosis,
    Reason,
    Requirements,
    Verdict,
    certify,
    diagnose_split,
    verify_assignment,
)

__version__ = "0.1.0"

__all__ = [
    "Certificate",
    "Diagnosis",
    "Reason",
    "Requirements",
    "Verdict",
    "certify",
    "diagnose_split",
    "verify_assignment",
    "__version__",
]
