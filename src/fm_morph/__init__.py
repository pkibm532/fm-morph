"""FM-MORPH: reliability-gated cross-modal fusion for IO-TKI refractoriness.

Package root for the code behind the manuscript on foundation-model-driven
multi-omics integration for predicting targeted therapy resistance in
metastatic clear-cell renal cell carcinoma.

Ref: Sec. 4.4-4.6, Algorithm 1 and Algorithm 2.
"""

from fm_morph.registry import (
    ABSTENTION_THRESHOLD,
    LAMBDA_AGREEMENT,
    LAMBDA_RECONSTRUCTION,
    MODALITIES,
    PROGRAMMES,
    REGIMENS,
    SITES,
)

__all__ = [
    "ABSTENTION_THRESHOLD",
    "LAMBDA_AGREEMENT",
    "LAMBDA_RECONSTRUCTION",
    "MODALITIES",
    "PROGRAMMES",
    "REGIMENS",
    "SITES",
]

__version__ = "1.0.0"
