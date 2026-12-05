"""Évaluation leave-one-out : chaque image sert de requête (elle-même exclue).

Métriques : Top-1, Précision@k, Rappel@k, mAP, Bull's eye (top 2n, protocole MPEG-7)
et courbe rappel-précision moyenne (11 points). Les classes à une seule image
n'ont rien à retrouver : elles ne servent pas de requête.
"""
import numpy as np

from retrieval import distances


def evaluate(index, family, metric, k=5):
    matrix = index.matrix(family)
    classes = index.classes
    sizes = {c: int((classes == c).sum()) for c in set(classes)}
    grid = np.linspace(0, 1, 11)
    top1, p_k, r_k, ap, bulls, curves = [], [], [], [], [], []
    per_class = {c: [] for c in sizes if sizes[c] > 1}
    for q in range(len(classes)):
        n = sizes[classes[q]]
        if n < 2:
            continue
        d = distances(matrix[q], matrix, metric)
        order = np.argsort(d, kind="stable")
        bulls.append((classes[order[:2 * n]] == classes[q]).sum() / n)     # requête incluse
        rel = classes[order[order != q]] == classes[q]
        total = int(rel.sum())
        cum = np.cumsum(rel)
        precision, recall = cum / np.arange(1, len(rel) + 1), cum / total
        top1.append(rel[0]); p_k.append(rel[:k].mean()); r_k.append(rel[:k].sum() / total)
        ap.append((precision * rel).sum() / total); per_class[classes[q]].append(ap[-1])
        curves.append([precision[recall >= r].max() if (recall >= r).any() else 0 for r in grid])
    return dict(top1=np.mean(top1), precision=np.mean(p_k), recall=np.mean(r_k), mAP=np.mean(ap),
                bulls_eye=np.mean(bulls), pr_curve=np.mean(curves, 0), recall_grid=grid,
                per_class={c: float(np.mean(v)) for c, v in per_class.items()})
