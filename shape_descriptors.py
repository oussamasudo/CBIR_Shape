"""Descripteurs de forme calculés sur la région et sur le contour (5 blocs).

Chaque descripteur est invariant à la translation et à l'échelle ; sauf `geom` (qui
dépend de la boîte englobante orientée), tous sont aussi invariants à la rotation.
"""
import cv2
import numpy as np

N_POINTS = 128   # nb de points de rééchantillonnage du contour


def _centroid(mask):
    m = cv2.moments(mask, binaryImage=True)
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def contour_points(mask, n=N_POINTS):
    """Contour externe principal rééchantillonné en n points équidistants (abscisse curviligne)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    closed = np.vstack([c, c[:1]])
    step = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0], np.cumsum(step)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    pts = np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)
    return pts, s[-1]


def _hist(values, bins, value_range):
    h, _ = np.histogram(values, bins=bins, range=value_range)
    return h / max(h.sum(), 1)


def hu_moments(mask, ctx):
    """7 moments de Hu de la région (échelle log)."""
    hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True))[:, 0]
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)


def fourier_descriptors(mask, ctx, k=16):
    """|c_k| / |c_0| de la signature « distance au centroïde » (k = 1..16)."""
    spectrum = np.abs(np.fft.fft(ctx["r"]))
    return spectrum[1:k + 1] / (spectrum[0] + 1e-12)


def geometric_descriptors(mask, ctx):
    """7 mesures globales : circularité, solidité, convexité, excentricité,
    allongement, rectangularité, rayon min / rayon max."""
    pts, perimeter = ctx["pts"].astype(np.float32), ctx["perimeter"]
    area = float(cv2.countNonZero(mask))
    hull = cv2.convexHull(pts)
    (_, _), (w, h), _ = cv2.minAreaRect(pts)
    w, h = max(w, 1.0), max(h, 1.0)
    mu = cv2.moments(mask, binaryImage=True)
    cov = np.array([[mu["mu20"], mu["mu11"]], [mu["mu11"], mu["mu02"]]]) / mu["m00"]
    ev = np.sort(np.linalg.eigvalsh(cov))
    return np.array([
        4 * np.pi * area / perimeter ** 2,
        area / (cv2.contourArea(hull) + 1e-12),
        cv2.arcLength(hull, True) / perimeter,
        np.sqrt(1 - ev[0] / (ev[1] + 1e-12)),
        min(w, h) / max(w, h),
        area / (w * h),
        ctx["r"].min() / (ctx["r"].max() + 1e-12),
    ])


def centroid_distance_histogram(mask, ctx, bins=16):
    """Histogramme des distances contour-centroïde normalisées par leur maximum."""
    return _hist(ctx["r"] / ctx["r"].max(), bins, (0, 1))


def curvature_histogram(mask, ctx, bins=12, step=4):
    """Histogramme de l'angle de rotation local |θ| du contour (courbure discrète)."""
    p = ctx["pts"]
    a, b = p - np.roll(p, step, 0), np.roll(p, -step, 0) - p
    angle = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    return _hist(angle, bins, (0, np.pi))


SHAPE_DESCRIPTORS = {
    "hu": hu_moments,
    "fourier": fourier_descriptors,
    "geom": geometric_descriptors,
    "cdist": centroid_distance_histogram,
    "curv": curvature_histogram,
}


def extract_shape_descriptors(mask):
    """Retourne {nom: vecteur} pour les 5 descripteurs de forme/contour."""
    mask = (mask != 0).astype(np.uint8)
    if cv2.countNonZero(mask) == 0:
        raise ValueError("Aucun pixel de silhouette détecté")
    pts, perimeter = contour_points(mask)
    c = _centroid(mask)
    ctx = {"pts": pts, "perimeter": perimeter, "r": np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])}
    return {name: np.asarray(f(mask, ctx), dtype=np.float64) for name, f in SHAPE_DESCRIPTORS.items()}
