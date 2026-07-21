from __future__ import annotations

import cv2
import numpy as np


def blur_score(image_bgr: np.ndarray) -> float:
    """Varianza del Laplaciano: a menor valor, mas borrosa la imagen."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
