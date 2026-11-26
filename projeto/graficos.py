"""Gráficos dos resultados (matplotlib, salvos em resultados/graficos)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from . import config as cfg

# Paleta: superfície clara, tinta neutra, 3 cores categóricas validadas para daltonismo
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
MUTED = "#898781"
GRADE = "#e1e0d9"
EIXO = "#c3c2b7"
CORES_GRUPOS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}
EXTRA = ["#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DIVERGENTE = LinearSegmentedColormap.from_list(
    "div", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a98", "#b32d2d"]
)

plt.rcParams.update({
    "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE, "savefig.facecolor": SUPERFICIE,
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "text.color": TINTA, "axes.labelcolor": TINTA_2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": EIXO, "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left",
})


def _cor(g):
    return CORES_GRUPOS.get(g, EXTRA[(g - 4) % len(EXTRA)])


def _salvar(fig, nome):
    cfg.DIR_GRAFICOS.mkdir(parents=True, exist_ok=True)
    caminho = cfg.DIR_GRAFICOS / nome
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return caminho


def silhueta(grupos_res):
    s = {int(k): v for k, v in grupos_res["silhueta_por_k"].items()}
    k_best = grupos_res["k_escolhido"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(list(s), list(s.values()), color=CORES_GRUPOS[1], lw=2, marker="o", ms=7,
            markeredgecolor=SUPERFICIE, markeredgewidth=2)
    ax.scatter([k_best], [s[k_best]], s=140, facecolor="none", edgecolor=TINTA, lw=1.5, zorder=5)
    ax.annotate(f"k escolhido = {k_best}\n(melhor silhueta com k ≥ {cfg.K_MIN})", (k_best, s[k_best]),
                xytext=(12, 10), textcoords="offset points", color=TINTA_2, fontsize=9)
    ax.set_title("Coeficiente de silhueta por número de grupos (k-means)")
    ax.set_xlabel("k")
    ax.set_ylabel("silhueta")
    return _salvar(fig, "01_silhueta_por_k.png")


def pca_2019(grupos_res, outliers_res, n_rotulos=6):
    df = grupos_res["_pca"]
    d19 = df[df.year == cfg.ANO_FINAL]
    var = grupos_res["pca_variancia_explicada"]
    destacar = [o["pais"] for o in outliers_res["outliers"][:n_rotulos]]
    referencia = ["Brazil", "United States", "China", "India", "Japan", "Nigeria", "South Africa"]

    fig, ax = plt.subplots(figsize=(9, 6.2))
    for g in sorted(d19.grupo.unique()):
        m = d19.grupo == g
        ax.scatter(d19.PC1[m], d19.PC2[m], s=46, color=_cor(g), edgecolor=SUPERFICIE, lw=1.2,
                   label=f"Grupo {g}", zorder=3)
    for _, r in d19[d19.country.isin(destacar + referencia)].iterrows():
        peso = "bold" if r.country in referencia else "normal"
        ax.annotate(r.country, (r.PC1, r.PC2), xytext=(5, 4), textcoords="offset points",
                    fontsize=8, color=TINTA_2, fontweight=peso)
    ax.set_title(f"Perfis de mortalidade dos países em {cfg.ANO_FINAL} (PCA)")
    ax.set_xlabel(f"PC1 ({var[0]:.0%} da variância) - crônicas  ←→  infecciosas/maternas/neonatais")
    ax.set_ylabel(f"PC2 ({var[1]:.0%} da variância)")
    ax.legend(frameon=False, loc="upper left")
    return _salvar(fig, "02_pca_grupos_2019.png")


def pca_trajetorias(grupos_res):
    df = grupos_res["_pca"]
    w = df.pivot(index="country", columns="year", values=["PC1", "PC2", "grupo"])
    a, b = cfg.ANO_INICIAL, cfg.ANO_FINAL
    mudou = w[("grupo", a)] != w[("grupo", b)]

    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.scatter(w[("PC1", a)], w[("PC2", a)], s=14, color=EIXO, zorder=2, label=str(a))
    for pais, r in w.iterrows():
        cor = _cor(int(r[("grupo", b)])) if mudou[pais] else GRADE
        ax.annotate("", xy=(r[("PC1", b)], r[("PC2", b)]), xytext=(r[("PC1", a)], r[("PC2", a)]),
                    arrowprops=dict(arrowstyle="-|>", color=cor, lw=1.4 if mudou[pais] else 0.7,
                                    alpha=0.95 if mudou[pais] else 0.8), zorder=3 if mudou[pais] else 1)
    for g in sorted(w.loc[mudou, ("grupo", b)].astype(int).unique()):
        ax.plot([], [], color=_cor(g), lw=2, label=f"mudou para o grupo {g}")
    ax.plot([], [], color=GRADE, lw=2, label="permaneceu no mesmo grupo")
    for pais in ["China", "India", "Bangladesh", "South Korea", "Turkey", "Peru", "Kuwait", "Eritrea"]:
        if pais in w.index:
            ax.annotate(pais, (w.loc[pais, ("PC1", b)], w.loc[pais, ("PC2", b)]), xytext=(4, 4),
                        textcoords="offset points", fontsize=8, color=TINTA_2)
    ax.set_title(f"Deslocamento dos países entre {a} e {b} (mesmo espaço PCA)")
    ax.set_xlabel("PC1 - crônicas  ←→  infecciosas/maternas/neonatais")
    ax.set_ylabel("PC2")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    return _salvar(fig, "03_pca_trajetorias_1990_2019.png")


def heatmap_perfis(grupos_res, atributos):
    pz = grupos_res["_perfil_z"].T
    pz = pz.loc[pz.mean(axis=1).index]
    pz = pz.reindex(pz[pz.columns[0]].sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(6.2, 9))
    lim = np.abs(pz.values).max()
    im = ax.imshow(pz.values, cmap=DIVERGENTE, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(pz.shape[1]), [f"Grupo {g}" for g in pz.columns])
    ax.set_yticks(range(pz.shape[0]), [cfg.nome(c) for c in pz.index])
    ax.grid(False)
    for i in range(pz.shape[0]):
        for j in range(pz.shape[1]):
            v = pz.values[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if abs(v) > lim * 0.6 else TINTA)
    cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
    cb.set_label("z-score médio (0 = média de todos os países)")
    cb.outline.set_visible(False)
    ax.set_title("Perfil de cada grupo por causa de morte")
    return _salvar(fig, "04_perfil_grupos_heatmap.png")


def outliers_barras(outliers_res):
    det = outliers_res["outliers"][::-1]
    nomes = [d["pais"] for d in det]
    vals = [d["distancia_ao_perfil_medio"] for d in det]
    ifo = [d["tambem_isolation_forest"] for d in det]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(nomes, vals, color=[CORES_GRUPOS[1] if f else "#86b6ef" for f in ifo], height=0.62)
    for i, (v, d) in enumerate(zip(vals, det)):
        c = d["causas_que_mais_diferenciam"][0]
        ax.text(v + 0.08, i, f'{c["causa"]} ({c["participacao_pct"]:.1f}%)', va="center", fontsize=8, color=TINTA_2)
    ax.set_xlim(0, max(vals) * 1.55)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("distância euclidiana ao perfil médio global (z-scores)")
    ax.set_title(f"Países mais atípicos em {cfg.ANO_FINAL}")
    ax.legend(handles=[Patch(color=CORES_GRUPOS[1], label="também detectado pelo Isolation Forest"),
                       Patch(color="#86b6ef", label="apenas pela distância")],
              frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2)
    return _salvar(fig, "05_outliers_2019.png")


def grandes_grupos(evol_res):
    g = evol_res["grandes_grupos_mediana_global"]
    nomes = list(g)
    v90 = [g[n]["mediana_1990_pct"] for n in nomes]
    v19 = [g[n]["mediana_2019_pct"] for n in nomes]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(nomes))
    ax.hlines(y, v90, v19, color=EIXO, lw=2)
    ax.scatter(v90, y, s=80, color=EIXO, zorder=3, label=str(cfg.ANO_INICIAL))
    ax.scatter(v19, y, s=80, color=CORES_GRUPOS[1], zorder=3, label=str(cfg.ANO_FINAL))
    for yi, a, b in zip(y, v90, v19):
        # rótulo do menor valor à esquerda do ponto, do maior à direita (evita sobreposição)
        for v, cor, lado in ((a, MUTED, a <= b), (b, TINTA, b < a)):
            ax.annotate(f"{v:.1f}%", (v, yi), xytext=(-9 if lado else 9, 0), textcoords="offset points",
                        ha="right" if lado else "left", va="center", fontsize=8, color=cor)
    ax.set_yticks(y, nomes)
    ax.set_ylim(-0.6, len(nomes) - 0.3)
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("participação mediana no total de mortes do país (%)")
    ax.set_title("Transição epidemiológica: mediana entre os países")
    ax.legend(frameon=False, ncols=2, fontsize=8, loc="lower right")
    return _salvar(fig, "06_grandes_grupos_1990_2019.png")


def gerar_todos(grupos_res, outliers_res, evol_res, atributos):
    return [
        silhueta(grupos_res),
        pca_2019(grupos_res, outliers_res),
        pca_trajetorias(grupos_res),
        heatmap_perfis(grupos_res, atributos),
        outliers_barras(outliers_res),
        grandes_grupos(evol_res),
    ]
