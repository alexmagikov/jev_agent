"""Shared polarity contract for the positive verifier and its audit."""
from decimal import Decimal
from math import isfinite

NOUL_SEMANTICS = 'correctness'


def error_probability(noul, semantics=NOUL_SEMANTICS):
    """Привести оценку Noul к оценке ошибки с учётом полярности ответа."""
    if type(noul) not in (int, float) or not isfinite(noul) or not 0 <= noul <= 1:
        raise ValueError('Invalid noul probability')
    if semantics == 'correctness':
        # Avoid e.g. 1 - 0.9 < 0.1 at an exact decision boundary.
        return float(Decimal('1') - Decimal(str(float(noul))))
    if semantics == 'error':
        return float(noul)
    raise ValueError('Unknown noul polarity; specify it explicitly for legacy traces')
