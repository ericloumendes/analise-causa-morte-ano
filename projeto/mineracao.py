"""Etapa 4 - Mineração / análise.

- Similaridade e distância (Euclidiana e Cosseno - Orange.distance), k vizinhos mais próximos
- Outliers: z-score por causa, IQR, distância ao perfil médio global e Isolation Forest (Orange)
- Agrupamento: k-means e hierárquico Ward (Orange.clustering), escolha de k pela silhueta
- PCA (Orange.projection) para visualização
- Evolução 1990 -> 2019: migração entre grupos e deslocamento de cada país
"""

import warnings

import numpy as np
import pandas as pd
from Orange.classification import IsolationForestLearner
from Orange.clustering import KMeans
from Orange.clustering.hierarchical import WARD, dist_matrix_clustering, leaves, top_clusters
from Orange.distance import Cosine, Euclidean
from Orange.projection import PCA
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, silhouette_score

from . import config as cfg
from .preparacao import DadosPreparados

warnings.filterwarnings("ignore", category=UserWarning, module="Orange")

PAISES_REFERENCIA = [
    "Brazil", "United States", "China", "India", "Nigeria",
    "South Africa", "Japan", "Russia", "Mexico", "Germany",
]


# --------------------------------------------------------------------------- utilidades
def _z_frame(dados: DadosPreparados) -> pd.DataFrame:
    """Matriz padronizada (países x causas) indexada por (país, ano)."""
    idx = pd.MultiIndex.from_frame(dados.chave[["country", "year"]])
    return pd.DataFrame(dados.tabela_orange.X, index=idx, columns=dados.atributos)


def _subtabela_ano(dados: DadosPreparados, ano: int):
    mask = (dados.chave.year == ano).to_numpy()
    return dados.tabela_orange[mask], dados.chave[mask].reset_index(drop=True)


def _prop_ano(dados: DadosPreparados, ano: int) -> pd.DataFrame:
    p = dados.proporcoes
    return p[p.year == ano].set_index("country")


def _pares(D: np.ndarray, nomes: list, n: int, maiores: bool) -> list:
    iu = np.triu_indices(len(nomes), 1)
    d = D[iu]
    ordem = np.argsort(d)[::-1] if maiores else np.argsort(d)
    return [
        {"pais_a": nomes[iu[0][i]], "pais_b": nomes[iu[1][i]], "distancia": round(float(d[i]), 3)}
        for i in ordem[:n]
    ]


# --------------------------------------------------------------------------- similaridade
def similaridade(dados: DadosPreparados, ano: int = cfg.ANO_FINAL, k: int = 5) -> dict:
    tab, chave = _subtabela_ano(dados, ano)
    nomes = chave.country.tolist()
    D_euc = np.asarray(Euclidean(tab))
    D_cos = np.asarray(Cosine(tab))

    vizinhos = []
    for i, pais in enumerate(nomes):
        ordem = [j for j in np.argsort(D_euc[i]) if j != i][:k]
        ordem_cos = [j for j in np.argsort(D_cos[i]) if j != i][:k]
        vizinhos.append({
            "pais": pais,
            **{f"vizinho_{r + 1}": nomes[j] for r, j in enumerate(ordem)},
            **{f"dist_{r + 1}": round(float(D_euc[i, j]), 3) for r, j in enumerate(ordem)},
            "sobreposicao_cosseno": len(set(ordem) & set(ordem_cos)) / k,
        })
    vizinhos = pd.DataFrame(vizinhos)

    iu = np.triu_indices(len(nomes), 1)
    rho = spearmanr(D_euc[iu], D_cos[iu]).statistic

    ref = vizinhos[vizinhos.pais.isin(PAISES_REFERENCIA)]
    return {
        "ano": ano,
        "n_paises": len(nomes),
        "pares_mais_semelhantes": _pares(D_euc, nomes, 10, maiores=False),
        "pares_mais_diferentes": _pares(D_euc, nomes, 5, maiores=True),
        "vizinhos_paises_referencia": {
            r["pais"]: [r[f"vizinho_{i + 1}"] for i in range(k)] for _, r in ref.iterrows()
        },
        "spearman_euclidiana_vs_cosseno": round(float(rho), 3),
        "sobreposicao_media_knn_euclidiana_cosseno": round(float(vizinhos.sobreposicao_cosseno.mean()), 3),
        "_vizinhos": vizinhos,
        "_D_euc": pd.DataFrame(D_euc, index=nomes, columns=nomes),
    }


# --------------------------------------------------------------------------- outliers
def outliers(dados: DadosPreparados, ano: int = cfg.ANO_FINAL) -> dict:
    tab, chave = _subtabela_ano(dados, ano)
    nomes = chave.country.tolist()
    Z = pd.DataFrame(tab.X, index=nomes, columns=dados.atributos)
    prop = _prop_ano(dados, ano).loc[nomes, dados.atributos]

    # (a) z-score por causa: desvio em relação à média do próprio ano
    Zc = (Z - Z.mean()) / Z.std()
    extremos = (
        Zc.stack().rename("z").reset_index().rename(columns={"level_0": "pais", "level_1": "causa"})
    )
    extremos = extremos[extremos.z.abs() > cfg.LIMIAR_Z].sort_values("z", ascending=False)
    extremos["participacao_pct"] = [round(prop.loc[p, c] * 100, 2) for p, c in zip(extremos.pais, extremos.causa)]
    extremos["mediana_global_pct"] = [round(prop[c].median() * 100, 2) for c in extremos.causa]

    # (b) IQR por causa sobre a proporção original
    q1, q3 = prop.quantile(0.25), prop.quantile(0.75)
    fora_iqr = (prop > q3 + 1.5 * (q3 - q1)) | (prop < q1 - 1.5 * (q3 - q1))
    iqr_por_causa = fora_iqr.sum().sort_values(ascending=False)

    # (c) distância euclidiana de cada país ao perfil médio global (centroide do ano)
    dist_media = np.sqrt(((Z - Z.mean()) ** 2).sum(axis=1)).sort_values(ascending=False)

    # (d) Isolation Forest (Orange) como segunda opinião, independente de distância
    modelo = IsolationForestLearner(contamination=cfg.CONTAMINACAO_IFOREST, random_state=cfg.SEMENTE)(tab)
    pred = modelo(tab)
    col = pred.get_column("Outlier")
    valores = pred.domain["Outlier"].values
    iforest = sorted(n for n, v in zip(nomes, col) if valores[int(v)] == "Yes")

    top = dist_media.head(cfg.TOP_OUTLIERS)
    detalhes = []
    for pais, d in top.items():
        causas_top = Zc.loc[pais].sort_values(ascending=False).head(3)
        detalhes.append({
            "pais": pais,
            "distancia_ao_perfil_medio": round(float(d), 2),
            "tambem_isolation_forest": pais in iforest,
            "causas_que_mais_diferenciam": [
                {
                    "causa": cfg.nome(c),
                    "z": round(float(z), 2),
                    "participacao_pct": round(float(prop.loc[pais, c] * 100), 2),
                    "mediana_global_pct": round(float(prop[c].median() * 100), 2),
                }
                for c, z in causas_top.items()
            ],
        })

    concordancia = len(set(top.index) & set(iforest))
    return {
        "ano": ano,
        "criterio_distancia": f"top {cfg.TOP_OUTLIERS} maiores distâncias ao perfil médio",
        "outliers": detalhes,
        "isolation_forest": iforest,
        "concordancia_top_distancia_vs_iforest": f"{concordancia} de {len(iforest)}",
        "n_valores_extremos_z": int(len(extremos)),
        "causas_com_mais_outliers_iqr": {cfg.nome(c): int(v) for c, v in iqr_por_causa.head(6).items()},
        "_extremos": extremos,
        "_dist_media": dist_media.rename("distancia_ao_perfil_medio"),
    }


# --------------------------------------------------------------------------- agrupamento
def agrupamento(dados: DadosPreparados) -> dict:
    tab = dados.tabela_orange
    X = tab.X

    silhuetas = {}
    rotulos_k = {}
    for k in range(2, cfg.K_MAX + 1):
        r = np.asarray(KMeans(n_clusters=k, n_init=20, random_state=cfg.SEMENTE)(tab))
        rotulos_k[k] = r
        silhuetas[k] = round(float(silhouette_score(X, r)), 4)

    k_best = max(range(cfg.K_MIN, cfg.K_MAX + 1), key=lambda k: silhuetas[k])
    rotulos = rotulos_k[k_best]

    # Hierárquico (Ward) com o mesmo k para verificar a estabilidade dos grupos
    arvore = dist_matrix_clustering(Euclidean(tab), linkage=WARD)
    hier = np.full(len(tab), -1)
    for i, no in enumerate(top_clusters(arvore, k_best)):
        hier[[folha.value.index for folha in leaves(no)]] = i
    ari = adjusted_rand_score(rotulos, hier)

    # Renumera grupos por % médio de doenças crônicas (grupo 1 = mais "crônico")
    grupos = dados.grupos.set_index(["country", "year"])
    chave = dados.chave
    cron = pd.Series(grupos.loc[list(zip(chave.country, chave.year)), "cronicas"].to_numpy())
    ordem = cron.groupby(rotulos).mean().sort_values(ascending=False).index.tolist()
    mapa = {old: new + 1 for new, old in enumerate(ordem)}
    rotulos = np.array([mapa[r] for r in rotulos])

    atribuicao = chave.assign(grupo=rotulos)

    # Perfis dos grupos
    Zdf = _z_frame(dados).reset_index(drop=True)
    prop = dados.proporcoes.set_index(["country", "year"]).loc[list(zip(chave.country, chave.year))].reset_index(drop=True)
    grp = grupos.loc[list(zip(chave.country, chave.year))].reset_index(drop=True)

    perfis = []
    for g in sorted(set(rotulos)):
        m = rotulos == g
        z_med = Zdf[m].mean().sort_values()
        membros = atribuicao[m]
        perfis.append({
            "grupo": int(g),
            "n_1990": int((membros.year == cfg.ANO_INICIAL).sum()),
            "n_2019": int((membros.year == cfg.ANO_FINAL).sum()),
            "grandes_grupos_pct": {
                cfg.NOMES_GRUPOS[c]: round(float(grp.loc[m, c].mean() * 100), 1) for c in cfg.GRUPOS_CAUSAS
            },
            "principais_causas_pct": {
                cfg.nome(c): round(float(v * 100), 1)
                for c, v in prop.loc[m, dados.atributos].mean().sort_values(ascending=False).head(6).items()
            },
            "causas_acima_da_media": [cfg.nome(c) for c in z_med.index[::-1][:4]],
            "causas_abaixo_da_media": [cfg.nome(c) for c in z_med.index[:3]],
            "exemplos_2019": membros[membros.year == cfg.ANO_FINAL].country.head(12).tolist(),
        })

    # PCA (Orange)
    pca = PCA(n_components=2, random_state=cfg.SEMENTE)(tab)
    coords = pca(tab).X[:, :2]
    cargas = pd.DataFrame(pca.components_[:2].T, index=dados.atributos, columns=["PC1", "PC2"])

    return {
        "algoritmo": "k-means (Orange), dados 1990+2019 juntos no mesmo espaço padronizado",
        "silhueta_por_k": silhuetas,
        "k_escolhido": int(k_best),
        "silhueta_k_escolhido": silhuetas[k_best],
        "ari_kmeans_vs_hierarquico_ward": round(float(ari), 3),
        "perfis": perfis,
        "pca_variancia_explicada": [round(float(v), 3) for v in pca.explained_variance_ratio_[:2]],
        "pca_cargas_pc1": {cfg.nome(c): round(float(v), 2) for c, v in cargas.PC1.sort_values().iloc[[0, 1, 2, -3, -2, -1]].items()},
        "pca_cargas_pc2": {cfg.nome(c): round(float(v), 2) for c, v in cargas.PC2.sort_values().iloc[[0, 1, 2, -3, -2, -1]].items()},
        "_atribuicao": atribuicao,
        "_pca": atribuicao.assign(PC1=coords[:, 0], PC2=coords[:, 1]),
        "_perfil_z": Zdf.groupby(rotulos).mean(),
    }


# --------------------------------------------------------------------------- evolução
def evolucao(dados: DadosPreparados, grupos_res: dict) -> dict:
    a = grupos_res["_atribuicao"].pivot(index="country", columns="year", values="grupo")
    a90, a19 = a[cfg.ANO_INICIAL], a[cfg.ANO_FINAL]
    transicoes = pd.crosstab(a90, a19, rownames=["grupo_1990"], colnames=["grupo_2019"])

    mudaram = a[a90 != a19].reset_index()
    mudaram.columns = ["pais", "grupo_1990", "grupo_2019"]
    resumo_mudancas = (
        mudaram.groupby(["grupo_1990", "grupo_2019"]).pais.apply(list).reset_index().to_dict("records")
    )

    Z = _z_frame(dados)
    z90 = Z.xs(cfg.ANO_INICIAL, level="year")
    z19 = Z.xs(cfg.ANO_FINAL, level="year").loc[z90.index]
    deslocamento = np.sqrt(((z19 - z90) ** 2).sum(axis=1)).sort_values(ascending=False)

    p = dados.proporcoes.drop(columns="code").set_index(["country", "year"])
    p90 = p.xs(cfg.ANO_INICIAL, level="year")
    p19 = p.xs(cfg.ANO_FINAL, level="year").loc[p90.index]
    delta = (p19 - p90) * 100

    maiores = []
    for pais, d in deslocamento.head(10).items():
        dd = delta.loc[pais, dados.atributos]
        top = dd.reindex(dd.abs().sort_values(ascending=False).index).head(3)
        maiores.append({
            "pais": pais,
            "deslocamento": round(float(d), 2),
            "grupo_1990": int(a90[pais]), "grupo_2019": int(a19[pais]),
            "maiores_variacoes_pp": {cfg.nome(c): round(float(v), 1) for c, v in top.items()},
        })

    g = dados.grupos.set_index(["country", "year"])
    global_grupos = {
        cfg.NOMES_GRUPOS[c]: {
            "mediana_1990_pct": round(float(g.xs(cfg.ANO_INICIAL, level="year")[c].median() * 100), 1),
            "mediana_2019_pct": round(float(g.xs(cfg.ANO_FINAL, level="year")[c].median() * 100), 1),
        }
        for c in cfg.GRUPOS_CAUSAS
    }
    cron = g["cronicas"].unstack("year")
    variacao_media_causas = delta[dados.atributos].median().sort_values()

    return {
        "paises_que_mudaram_de_grupo": int(len(mudaram)),
        "total_paises": int(len(a)),
        "transicoes": {f"{i}->{j}": int(transicoes.loc[i, j]) for i in transicoes.index for j in transicoes.columns if transicoes.loc[i, j] > 0},
        "mudancas_detalhadas": resumo_mudancas,
        "maiores_deslocamentos": maiores,
        "grandes_grupos_mediana_global": global_grupos,
        "paises_com_cronicas_acima_50pct": {
            str(cfg.ANO_INICIAL): int((cron[cfg.ANO_INICIAL] > 0.5).sum()),
            str(cfg.ANO_FINAL): int((cron[cfg.ANO_FINAL] > 0.5).sum()),
        },
        "causas_que_mais_cairam_mediana_pp": {cfg.nome(c): round(float(v), 2) for c, v in variacao_media_causas.head(4).items()},
        "causas_que_mais_subiram_mediana_pp": {cfg.nome(c): round(float(v), 2) for c, v in variacao_media_causas.tail(4)[::-1].items()},
        "_transicoes": transicoes,
        "_deslocamento": deslocamento.rename("deslocamento_1990_2019"),
    }
