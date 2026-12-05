"""CBIR par la forme — terminal.

  python main.py recherche bat-2.jpg --vecteur squelette --distance manhattan --top 5
  python main.py evaluer --top 5
"""
from argparse import ArgumentParser
from pathlib import Path
import sys

from evaluation import evaluate
from preprocessing import preprocess_image
from retrieval import DISTANCES, FAMILIES, blocks_of, build_index, class_of, image_paths, rank_images

SOURCE = Path(__file__).resolve().parent / "Formes"


def load_index(parser):
    if not SOURCE.is_dir():
        parser.error(f"Dossier d'images introuvable : {SOURCE}")
    index, errors = build_index(image_paths(SOURCE))
    for error in errors:
        print(f"Image ignorée : {error}", file=sys.stderr)
    return index


def cmd_search(args, parser):
    query = Path(args.image).expanduser()
    if not query.is_file() and query == Path(query.name):
        query = SOURCE / query
    if not query.is_file():
        parser.error(f"Image requête introuvable : {query}")
    index = load_index(parser)
    family = args.vecteur
    try:
        results = rank_images(index, blocks_of(preprocess_image(query)), family, args.distance, args.top, exclude=query)
    except ValueError as error:
        parser.error(str(error))
    cls = class_of(query)
    known = cls in set(index.classes)
    dim = index.matrix(family).shape[1]
    print(f"Requête : {query.name} (classe {cls}) | vecteur : {family} (dim {dim}) | distance : {args.distance}\n")
    print(f"{'rang':>4}  {'image':<18}{'classe':<11}{'distance':>9}")
    hits = 0
    for rank, (path, dist, c) in enumerate(results, 1):
        ok = known and c == cls
        hits += ok
        print(f"{rank:>4}  {path.name:<18}{c:<11}{dist:>9.4f}  {'ok' if ok else ('' if not known else 'x')}")
    if known:
        print(f"\nPrécision@{args.top} = {hits / args.top:.2f}")


def cmd_eval(args, parser):
    index = load_index(parser)
    classes = sorted(set(index.classes))
    print(f"Base : {len(index.paths)} images, {len(classes)} classes | leave-one-out | k = {args.top}")
    for metric in ([args.distance] if args.distance else DISTANCES):
        print(f"\nDistance {metric}")
        print(f"{'vecteur':<11}{'dim':>4}{'Top-1':>8}{'P@k':>8}{'R@k':>8}{'mAP':>8}{'BullsEye':>10}")
        for family in list(index.raw) + list(FAMILIES):
            r = evaluate(index, family, metric, args.top)
            mark = "  <-" if family in FAMILIES else ""
            print(f"{family:<11}{index.matrix(family).shape[1]:>4}{r['top1']:>8.3f}{r['precision']:>8.3f}"
                  f"{r['recall']:>8.3f}{r['mAP']:>8.3f}{r['bulls_eye']:>10.3f}{mark}")


def main():
    parser = ArgumentParser(description="Recherche d'images par la forme (contour / squelette).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    vec = dict(default="concat", help=f"{' | '.join(FAMILIES)} ou un descripteur isolé (hu, fourier, sk_topo...)")
    s = sub.add_parser("recherche", help="Images les plus proches d'une requête.")
    s.add_argument("image", help="Nom (dans Formes/) ou chemin de l'image requête.")
    s.add_argument("--vecteur", **vec)
    s.add_argument("--distance", choices=DISTANCES, default="euclidienne")
    s.add_argument("--top", type=int, default=5)
    e = sub.add_parser("evaluer", help="Performances leave-one-out sur toute la base.")
    e.add_argument("--distance", choices=DISTANCES, help="Une seule distance (défaut : les trois).")
    e.add_argument("--top", type=int, default=5, help="k pour Précision@k et Rappel@k.")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top doit être supérieur ou égal à 1.")
    (cmd_search if args.cmd == "recherche" else cmd_eval)(args, parser)


if __name__ == "__main__":
    main()
