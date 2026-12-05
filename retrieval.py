"""Index, vecteurs de caractéristiques, distances et classement.

Trois familles de vecteurs :  forme (contour) | squelette | concat (les deux).
Un descripteur isolé (ex. "fourier", "sk_width") est aussi accepté comme famille.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from preprocessing import preprocess_image
from shape_descriptors import SHAPE_DESCRIPTORS, extract_shape_descriptors
from skeletonization import SKELETON_DESCRIPTORS, extract_skeleton_descriptors

IMAGE_EXTENSIONS = (".webp", ".png", ".jpg", ".jpeg", ".bmp")
FAMILIES = {
    "forme": list(SHAPE_DESCRIPTORS),
    "squelette": list(SKELETON_DESCRIPTORS),
    "concat": list(SHAPE_DESCRIPTORS) + list(SKELETON_DESCRIPTORS),
}
DISTANCES = ("euclidienne", "manhattan", "cosinus")


def image_paths(directory):
    return sorted(p for p in Path(directory).iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def class_of(path):
    """bat-16.jpg -> 'bat'  (classe = nom avant le numéro)."""
    return re.sub(r"[-_]?\d+$", "", Path(path).stem)


def blocks_of(mask):
    """Tous les descripteurs bruts d'une silhouette : {nom: vecteur}."""
    return {**extract_shape_descriptors(mask), **extract_skeleton_descriptors(mask)}


@dataclass
class Index:
    paths: list
    classes: np.ndarray
    raw: dict                                   # nom -> (N, d)
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)

    def __post_init__(self):
        self.mean = {k: v.mean(0) for k, v in self.raw.items()}
        self.std = {k: v.std(0) + 1e-9 for k, v in self.raw.items()}

    def normalize(self, name, value):
        """z-score (statistiques de la base), écrêtage ±5, pondération 1/√dim par descripteur."""
        z = np.clip((value - self.mean[name]) / self.std[name], -5, 5)
        return z / np.sqrt(value.shape[-1])

    def names(self, family):
        if family in FAMILIES:
            return FAMILIES[family]
        if family in self.raw:
            return [family]
        raise ValueError(f"Vecteur inconnu : {family}")

    def matrix(self, family):
        return np.concatenate([self.normalize(n, self.raw[n]) for n in self.names(family)], axis=1)

    def vector(self, blocks, family):
        return np.concatenate([self.normalize(n, blocks[n]) for n in self.names(family)])


def build_index(paths):
    kept, blocks, errors = [], [], []
    for path in paths:
        try:
            blocks.append(blocks_of(preprocess_image(path)))
            kept.append(path)
        except ValueError as error:
            errors.append(str(error))
    raw = {n: np.stack([b[n] for b in blocks]) for n in blocks[0]} if blocks else {}
    return Index(kept, np.array([class_of(p) for p in kept]), raw), errors


def distances(query, matrix, metric):
    if metric == "euclidienne":
        return np.linalg.norm(matrix - query, axis=1)
    if metric == "manhattan":
        return np.abs(matrix - query).sum(1)
    if metric == "cosinus":
        return 1 - matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query) + 1e-12)
    raise ValueError(f"Distance inconnue : {metric}")


def rank_images(index, blocks, family, metric, top=None, exclude=None, *, votes=None):
    """Classe les images par distance, avec ajustement facultatif selon les avis de pertinence."""
    query = index.vector(blocks, family)
    matrix = index.matrix(family)
    exclude = Path(exclude).resolve() if exclude is not None else None
    eligible = [i for i, path in enumerate(index.paths) if exclude is None or path.resolve() != exclude]

    votes = votes or {}
    rated = {i: votes[index.paths[i].name] for i in eligible if index.paths[i].name in votes}
    liked = [i for i, vote in rated.items() if vote == 1]
    disliked = [i for i, vote in rated.items() if vote == 0]
    refined_query = query.copy()
    # Variante de Rocchio ancrée sur la requête, avec un poids négatif plus faible.
    if liked:
        refined_query += 0.5 * (matrix[liked].mean(axis=0) - query)
    if disliked:
        refined_query -= 0.15 * (matrix[disliked].mean(axis=0) - query)

    d = distances(refined_query, matrix, metric)
    order = [eligible[i] for i in np.argsort(d[eligible], kind="stable")]
    if rated:
        priority = {1: -1, 0: 1}
        order.sort(key=lambda i: priority.get(rated.get(i), 0))
    order = order[:top] if top else order
    return [(index.paths[i], float(d[i]), index.classes[i]) for i in order]
