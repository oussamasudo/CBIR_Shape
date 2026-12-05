"""Squelette (Zhang-Suen + élagage des épines) et 5 descripteurs de squelette."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

SPUR_MIN = 10                      # branches terminales plus courtes (px) = épines supprimées
_K8 = np.ones((3, 3), dtype=bool)


def _degree(skel):
    kernel = np.ones((3, 3), np.uint8); kernel[1, 1] = 0
    return cv2.filter2D(skel.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT) * skel


def _prune(skel):
    skel = skel.copy()
    for _ in range(2):
        deg = _degree(skel)
        junction_zone = ndi.binary_dilation(skel & (deg >= 3), structure=_K8)
        labels, n = ndi.label(skel & ~junction_zone, structure=_K8)
        ends = skel & (deg == 1)
        near = ndi.binary_dilation(junction_zone, structure=_K8)
        changed = False
        for i in range(1, n + 1):
            branch = labels == i
            if branch.sum() < SPUR_MIN and (branch & ends).any() and (branch & near).any():
                skel[branch] = False
                changed = True
        if not changed:
            break
        skel = skeletonize(skel)
    return skel


def skeletonize_image(image):
    """Squelette (booléen) d'une silhouette 2D : Zhang-Suen puis élagage des épines."""
    if image.ndim != 2 or image.size == 0:
        raise ValueError("Une image binaire 2D non vide est requise")
    foreground = image != 0
    if not foreground.any():
        raise ValueError("Aucun pixel de silhouette détecté")
    return _prune(skeletonize(foreground, method="zhang"))


def skeleton_stats(skeleton):
    """Extrémités, jonctions et branches du squelette."""
    deg = _degree(skeleton)
    ends = skeleton & (deg == 1)
    zone = ndi.binary_dilation(skeleton & (deg >= 3), structure=_K8)
    _, n_junctions = ndi.label(zone, structure=_K8)
    labels, n_branches = ndi.label(skeleton & ~zone, structure=_K8)
    lengths = (np.array(ndi.sum(skeleton & ~zone, labels, range(1, n_branches + 1)))
               if n_branches else np.zeros(1))
    return ends, n_junctions, n_branches, lengths


def _hist(values, bins, value_range):
    h, _ = np.histogram(values, bins=bins, range=value_range)
    return h / max(h.sum(), 1)


def sk_topology(ctx):
    """Nb d'extrémités / jonctions / branches ; longueur totale, moyenne, écart-type, max (/ √aire)."""
    a = ctx["sqrt_area"]; lens = ctx["lengths"]
    return np.array([ctx["ends"].sum(), ctx["n_junctions"], ctx["n_branches"], ctx["skeleton"].sum() / a,
                     lens.mean() / a, lens.std() / a, lens.max() / a])


def sk_radial(ctx, bins=12):
    """Histogramme des distances pixels du squelette -> centroïde."""
    ys, xs = np.nonzero(ctx["skeleton"])
    r = np.hypot(xs - ctx["centroid"][0], ys - ctx["centroid"][1])
    return _hist(r / ctx["rmax"], bins, (0, 1))


def sk_width(ctx, bins=8):
    """Épaisseur le long du squelette (transformée en distance) : histogramme + moyenne, écart-type."""
    v = ctx["dt"][ctx["skeleton"]]
    return np.concatenate([_hist(v / (v.max() + 1e-12), bins, (0, 1)),
                           [v.mean() / ctx["sqrt_area"], v.std() / ctx["sqrt_area"]]])


def sk_endpoints(ctx, bins=8):
    """Histogramme des distances extrémités -> centroïde."""
    ys, xs = np.nonzero(ctx["ends"])
    if len(xs) == 0:
        return np.zeros(bins)
    r = np.hypot(xs - ctx["centroid"][0], ys - ctx["centroid"][1])
    return _hist(r / ctx["rmax"], bins, (0, 1))


def sk_hu(ctx):
    """7 moments de Hu du squelette (dilaté d'1 px)."""
    sk = ndi.binary_dilation(ctx["skeleton"], structure=_K8).astype(np.uint8)
    hu = cv2.HuMoments(cv2.moments(sk, binaryImage=True))[:, 0]
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)


SKELETON_DESCRIPTORS = {
    "sk_topo": sk_topology,
    "sk_radial": sk_radial,
    "sk_width": sk_width,
    "sk_ends": sk_endpoints,
    "sk_hu": sk_hu,
}


def extract_skeleton_descriptors(mask):
    """Retourne {nom: vecteur} pour les 5 descripteurs de squelette (calculés depuis la silhouette)."""
    mask = (mask != 0).astype(np.uint8)
    skeleton = skeletonize_image(mask)
    if not skeleton.any():
        raise ValueError("Squelette vide")
    ends, n_junctions, n_branches, lengths = skeleton_stats(skeleton)
    m = cv2.moments(mask, binaryImage=True)
    centroid = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    ys, xs = np.nonzero(mask)
    ctx = dict(skeleton=skeleton, ends=ends, n_junctions=n_junctions, n_branches=n_branches,
               lengths=lengths, centroid=centroid, sqrt_area=np.sqrt(m["m00"]),
               rmax=np.hypot(xs - centroid[0], ys - centroid[1]).max() + 1e-12,
               dt=ndi.distance_transform_edt(mask))
    return {name: np.asarray(f(ctx), dtype=np.float64) for name, f in SKELETON_DESCRIPTORS.items()}
