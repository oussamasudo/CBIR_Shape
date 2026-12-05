"""Interface web — streamlit run app.py  (python -m streamlit run app.py)"""
import sqlite3
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu

from evaluation import evaluate
from feedback_store import load_votes, save_vote
from preprocessing import preprocess_image, preprocess_silhouette
from retrieval import DISTANCES, FAMILIES, IMAGE_EXTENSIONS, blocks_of, build_index, class_of, image_paths, rank_images
from shape_descriptors import contour_points
from skeletonization import skeleton_stats, skeletonize_image

st.set_page_config(page_title="CBIR · Forme", page_icon=":material/image_search:", layout="wide")
st.html("""
<style>
.block-container {padding-top: 4.75rem; max-width: 1250px;}
.hero {
    padding: clamp(1.25rem, 3vw, 2rem) clamp(1.25rem, 4vw, 2.5rem);
    border: 1px solid #245448;
    border-radius: 20px;
    background: linear-gradient(110deg, #102721, #194C3F 70%, #206653);
    box-shadow: 0 8px 24px rgba(16, 39, 33, .1);
}
.hero h1 {
    margin: 0;
    padding: 0;
    color: #F3FFF8;
    font-size: clamp(1.55rem, 1.15rem + 1.45vw, 2.4rem);
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: -.025em;
}
.hero p {
    max-width: 62ch;
    margin: .65rem 0 0;
    color: #D5E9E2;
    font-size: 1rem;
    line-height: 1.5;
}
.meta {display:flex; justify-content:space-between; align-items:center; font-size:.8rem; margin-top:.3rem;}
.rank {font-weight:700;} .dist {opacity:.7; font-variant-numeric: tabular-nums;}
.badge {display:inline-block; padding:1px 8px; border-radius:999px; font-size:.72rem; font-weight:600;}
.b-ok {background:#22c55e25; color:#15803d;} .b-ko {background:#ef444425; color:#b91c1c;} .b-n {background:#88888825;}
</style>
""")

with st.sidebar:
    st.subheader(":material/image_search: CBIR Shape", anchor=False)
    page = option_menu(
        menu_title=None,
        options=["Recherche", "Comparaison", "Évaluation"],
        icons=["search", "columns-gap", "bar-chart-line"],
        orientation="vertical",
        key="navigation",
        styles={
            "container": {"padding": "0", "background-color": "transparent"},
            "icon": {"font-size": "1rem", "margin-right": "0.7rem"},
            "nav-link": {
                "color": "#C9DDD6",
                "font-family": "system-ui, sans-serif",
                "font-size": "0.95rem",
                "font-weight": "500",
                "border-radius": "10px",
                "padding": "0.65rem 0.85rem",
                "--hover-color": "#1A3831",
            },
            "nav-link-selected": {
                "background-color": "#245448",
                "color": "#ECFBF4",
                "font-weight": "650",
                "box-shadow": "inset 3px 0 0 #68DDB5",
            },
        },
    )

title, description = {
    "Recherche": (
        "Recherche d’images par la forme",
        "Trouve des silhouettes similaires à partir d’une image de la base ou d’un fichier.",
    ),
    "Comparaison": (
        "Comparer les vecteurs",
        "Les résultats du contour, du squelette et de leur combinaison pour une même requête.",
    ),
    "Évaluation": (
        "Performances du système",
        "Mesure la qualité de la recherche sur l’ensemble de la base d’images.",
    ),
}[page]
st.html(f'<header class="hero"><h1>{title}</h1><p>{description}</p></header>')

DIRECTORY = Path(__file__).resolve().parent / "Formes"
VECTEURS = {"forme": "Forme / contour", "squelette": "Squelette", "concat": "Concaténation"}
DISTANCE_LABEL = {"euclidienne": "Euclidienne (L2)", "manhattan": "Manhattan (L1)", "cosinus": "Cosinus"}


@st.cache_resource(show_spinner="Indexation des images…")
def cached_index(versions):
    return build_index([p for p, _, _ in versions])


@st.cache_data(show_spinner=False, max_entries=1024)
def silhouette(path):
    return preprocess_image(path)


@st.cache_data(show_spinner="Évaluation leave-one-out…")
def cached_eval(_index, versions, k):
    return {(f, m): evaluate(_index, f, m, k) for m in DISTANCES for f in list(_index.raw) + list(FAMILIES)}


paths = image_paths(DIRECTORY) if DIRECTORY.is_dir() else []
if not paths:
    st.error("Ajoute des images au dossier Formes/ pour lancer une recherche.")
    st.stop()
versions = tuple((p, p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
index, errors = cached_index(versions)
if errors:
    st.warning(f"{len(errors)} image(s) n'ont pas pu être indexées.")
names = {p.name: p for p in index.paths}

with st.sidebar:
    st.markdown("**Paramètres**")
    source = st.radio("Requête", ("Base d'images", "Fichier local"), horizontal=True)
    upload = None
    if source == "Base d'images":
        keys = list(names)
        qname = st.selectbox("Image requête", keys, index=keys.index("bat-2.jpg") if "bat-2.jpg" in keys else 0)
    else:
        upload = st.file_uploader("Image requête", type=[e[1:] for e in IMAGE_EXTENSIONS])
    vecteur = st.selectbox("Vecteur de caractéristiques", list(VECTEURS), format_func=VECTEURS.get)
    metric = st.selectbox("Distance", DISTANCES, format_func=DISTANCE_LABEL.get, index=1)
    k = st.slider("Nombre de résultats", 1, 30, 5)
    with st.expander("Descripteur individuel", icon=":material/tune:"):
        single = st.selectbox("Utiliser un seul descripteur", ["—"] + list(index.raw))
    family = vecteur if single == "—" else single
    st.caption(f":material/database: {len(index.paths)} images · {len(set(index.classes))} classes")

if page != "Évaluation":
    try:
        if source == "Base d'images":
            exclude, original, qlabel = names[qname], cv2.imread(str(names[qname]), cv2.IMREAD_GRAYSCALE), qname
        else:
            if upload is None:
                st.info("Charge une image depuis ton ordinateur pour lancer la recherche.")
                st.stop()
            original = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
            qlabel = upload.name
            exclude = names.get(upload.name) if upload.name in names and names[upload.name].read_bytes() == upload.getvalue() else None
        if original is None:
            raise ValueError(f"Image illisible : {qlabel}")
        mask = preprocess_silhouette(original)
        blocks = blocks_of(mask)
    except (OSError, ValueError, cv2.error) as error:
        st.error(str(error))
        st.stop()
    qclass = class_of(qlabel)
    qclass = qclass if qclass in set(index.classes) else None


def record_feedback(widget_key, query_id, query_name, result_name):
    try:
        save_vote(query_id, query_name, result_name, st.session_state[widget_key])
    except sqlite3.Error:
        st.toast("L’avis n’a pas pu être enregistré. Réessaie dans un instant.", icon=":material/error:")


def grid(results, ncols=5, *, feedback_query_id=None, votes=None, show_rank=True):
    for start in range(0, len(results), ncols):
        for col, (rank, (path, dist, cls)) in zip(st.columns(ncols), enumerate(results[start:start + ncols], start + 1)):
            if qclass is None:
                badge = f'<span class="badge b-n">{cls}</span>'
            else:
                ok = cls == qclass
                badge = f'<span class="badge b-{"ok" if ok else "ko"}">{"✓" if ok else "✗"} {cls}</span>'
            with col, st.container(border=True):
                st.image(silhouette(path), width="stretch")
                rank_label = f'<span class="rank">#{rank}</span>' if show_rank else ""
                st.markdown(f'<div class="meta">{rank_label}{badge}</div>'
                            f'<div class="meta"><span>{path.name}</span><span class="dist">{dist:.3f}</span></div>',
                            unsafe_allow_html=True)
                if votes is not None:
                    widget_key = f"relevance:{feedback_query_id}:{path.name}"
                    st.session_state[widget_key] = votes.get(path.name)
                    st.feedback("thumbs", key=widget_key, on_change=record_feedback,
                                args=(widget_key, feedback_query_id, qlabel, path.name))


def ap_k(results_all, k, *, total_relevant=None):
    hits = np.array([c == qclass for _, _, c in results_all], dtype=bool)
    total = hits.sum() if total_relevant is None else total_relevant
    cum = np.cumsum(hits)
    ap = float((cum / np.arange(1, len(hits) + 1) * hits).sum() / total) if total else 0.0
    precision = hits[:k].mean() if hits.size else 0.0
    return precision, ap, bool(hits.size and hits[0])


if page == "Recherche":
    st.subheader("Requête")
    skeleton = skeletonize_image(mask)
    ends, n_junctions, _, _ = skeleton_stats(skeleton)
    rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    contour_view = rgb.copy()
    pts, _ = contour_points((mask > 0).astype(np.uint8))
    cv2.polylines(contour_view, [pts.astype(np.int32).reshape(-1, 1, 2)], True, (239, 68, 68), 2)
    skeleton_view = (rgb * 0.35).astype(np.uint8)
    skeleton_view[skeleton] = (250, 204, 21)
    skeleton_view[cv2.dilate(ends.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = (239, 68, 68)
    for col, (img, cap) in zip(st.columns(4), [(original, "Originale"), (mask, "Silhouette prétraitée"),
                                                (contour_view, "Contour"),
                                                (skeleton_view, f"Squelette · {int(ends.sum())} extrémités · {n_junctions} jonctions")]):
        col.image(img, caption=cap, width="stretch")
    query_digest = sha256(str(original.shape).encode("ascii"))
    query_digest.update(original.tobytes())
    query_id = query_digest.hexdigest()
    try:
        votes = load_votes(query_id)
    except sqlite3.Error:
        votes = None

    ranked = rank_images(index, blocks, family, metric, exclude=exclude, votes=votes)
    votes_by_name = votes or {}
    recommended = [result for result in ranked if votes_by_name.get(result[0].name) != 0]
    shown = recommended[:k]
    shown_names = {path.name for path, _, _ in shown}
    other_rated = [result for result in ranked if result[0].name in votes_by_name and result[0].name not in shown_names]

    st.subheader("Images les plus similaires")
    st.caption(f"**{VECTEURS.get(family, family)}** · dim {index.matrix(family).shape[1]} · {DISTANCE_LABEL[metric]}"
               + (f" · classe de la requête : {qclass}" if qclass else ""))
    if votes is None:
        st.warning("Les avis de pertinence sont momentanément indisponibles.")
    elif any(path.name in votes for path, _, _ in ranked):
        st.caption("Tes avis affinent le classement pour cette requête.")
    else:
        st.caption("Vote avec 👍 ou 👎 sous une image pour affiner les résultats.")

    if shown:
        grid(shown, feedback_query_id=query_id, votes=votes)
    else:
        st.info("Aucune image à recommander. Tu peux revoir tes avis ci-dessous.")

    if other_rated:
        with st.expander(f"Autres images évaluées ({len(other_rated)})", icon=":material/rate_review:"):
            st.caption("Retrouve ici les images écartées ou déjà évaluées. Tu peux modifier ou retirer ton avis.")
            grid(other_rated, feedback_query_id=query_id, votes=votes, show_rank=False)

    if qclass:
        total_relevant = sum(cls == qclass for _, _, cls in ranked)
        precision, ap, first = ap_k(recommended, k, total_relevant=total_relevant)
        for col, (label, value) in zip(st.columns(3), [(f"Précision@{k}", f"{precision:.2f}"), ("AP (cette requête)", f"{ap:.2f}"),
                                                       ("1er résultat correct", "Oui" if first else "Non")]):
            col.metric(label, value)

elif page == "Comparaison":
    st.caption(f"Distance : {DISTANCE_LABEL[metric]} · k = {min(k, 10)}")
    rows = []
    for f in FAMILIES:
        results = rank_images(index, blocks, f, metric, exclude=exclude)
        st.markdown(f"##### {VECTEURS[f]}")
        grid(results[:min(k, 10)], ncols=min(k, 10, 5))
        if qclass:
            p, ap, first = ap_k(results, k)
            rows.append({"Vecteur": VECTEURS[f], f"P@{k}": p, "Top-1": float(first), "AP": ap})
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("Vecteur").style.format("{:.3f}").background_gradient(cmap="Greens"), width="stretch")

elif page == "Évaluation":
    st.caption("Leave-one-out : chaque image sert de requête (elle-même exclue). Les classes à une seule image sont ignorées. "
               "Bull's eye = part de la classe retrouvée dans les 2n premiers résultats (protocole MPEG-7).")
    if st.button("Lancer l'évaluation sur toute la base", type="primary"):
        st.session_state["eval"] = cached_eval(index, versions, k)
    results_eval = st.session_state.get("eval")
    if results_eval is None:
        st.info("Clique sur le bouton pour calculer les métriques.")
    else:
        sel = st.segmented_control("Distance affichée", DISTANCES, default=metric, format_func=DISTANCE_LABEL.get) or metric
        feats = list(index.raw) + list(FAMILIES)
        df = pd.DataFrame([{"Vecteur": f, "Dim": index.matrix(f).shape[1], "Top-1": results_eval[(f, sel)]["top1"],
                            f"P@{k}": results_eval[(f, sel)]["precision"], f"R@{k}": results_eval[(f, sel)]["recall"],
                            "mAP": results_eval[(f, sel)]["mAP"], "Bull's eye": results_eval[(f, sel)]["bulls_eye"]} for f in feats]).set_index("Vecteur")
        for col, f in zip(st.columns(3), FAMILIES):
            r = results_eval[(f, sel)]
            col.metric(VECTEURS[f], f"mAP {r['mAP']:.3f}", f"Top-1 {r['top1']:.3f}", delta_color="off")
        st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if c != "Dim"})
                     .background_gradient(cmap="Greens", subset=["mAP", "Top-1", "Bull's eye"]), width="stretch")
        left, right = st.columns(2)
        with left:
            st.markdown("**Courbes rappel – précision moyennes**")
            curves = pd.DataFrame({VECTEURS[f]: results_eval[(f, sel)]["pr_curve"] for f in FAMILIES},
                                  index=results_eval[("concat", sel)]["recall_grid"])
            curves.index.name = "Rappel"
            st.line_chart(curves)
        with right:
            st.markdown("**mAP par classe**")
            st.bar_chart(pd.DataFrame({VECTEURS[f]: results_eval[(f, sel)]["per_class"] for f in FAMILIES}))
        st.markdown("**Effet de la distance (mAP)**")
        st.dataframe(pd.DataFrame({DISTANCE_LABEL[m]: {VECTEURS[f]: results_eval[(f, m)]["mAP"] for f in FAMILIES} for m in DISTANCES})
                     .style.format("{:.3f}").background_gradient(cmap="Greens", axis=1), width="stretch")
