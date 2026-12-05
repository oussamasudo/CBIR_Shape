"""Prétraitement : image niveaux de gris -> silhouette binaire propre, centrée, à taille fixe.

Pourquoi chaque étape :
  - Otsu           : les JPEG ont des niveaux parasites autour de 0/255 ; seuil automatique.
  - polarité       : forme toujours en blanc, même si l'image est inversée.
  - nettoyage      : fermeture + petits trous remplis + petits débris supprimés
                     (évite contours et squelettes parasites).
  - recadrage/échelle : invariance à la translation et à l'échelle (plus grand côté = size - 16).
"""
import cv2
import numpy as np

MARGIN = 8


def preprocess_image(path, size=256):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Image illisible : {path}")
    try:
        return preprocess_silhouette(image, size)
    except ValueError as error:
        raise ValueError(f"{error} : {path}") from error


def _remove_small(binary, min_ratio, relative_to_largest=False):
    """Supprime les composantes blanches trop petites."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA]
    ref = areas.max() if relative_to_largest else areas.sum()
    keep = [i + 1 for i, a in enumerate(areas) if a >= min_ratio * ref]
    return np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)


def _fill_small_holes(binary, max_ratio):
    """Remplit les trous intérieurs dont l'aire < max_ratio * aire de la forme."""
    area = cv2.countNonZero(binary)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(255 - binary, connectivity=4)
    filled = binary.copy()
    h, w = binary.shape
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        touches_border = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_border and a < max_ratio * area:
            filled[labels == i] = 255
    return filled


def preprocess_silhouette(image, size=256):
    """Transforme une image en niveaux de gris en un masque binaire (0/255) centré."""
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]])
    if border.mean() > 127:                      # fond blanc -> on inverse
        binary = 255 - binary

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = _fill_small_holes(binary, 0.02)
    binary = _remove_small(binary, 0.01)                              # débris < 1 %
    binary = _remove_small(binary, 0.05, relative_to_largest=True)    # morceaux < 5 % du plus grand

    points = cv2.findNonZero(binary)
    if points is None:
        raise ValueError("Aucun objet")
    x, y, w, h = cv2.boundingRect(points)
    cropped = binary[y:y + h, x:x + w]

    scale = (size - 2 * MARGIN) / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    resized = np.where(resized > 127, 255, 0).astype(np.uint8)

    result = np.zeros((size, size), dtype=np.uint8)
    x0, y0 = (size - new_w) // 2, (size - new_h) // 2
    result[y0:y0 + new_h, x0:x0 + new_w] = resized
    return result
