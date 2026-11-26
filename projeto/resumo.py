"""Etapa 5 - Resultado estruturado: tabelas em CSV e o resumo (JSON) que vai para a LLM."""

import json

from . import config as cfg
from .preparacao import DadosPreparados


def _publico(d: dict) -> dict:
    """Remove as chaves internas (DataFrames/matrizes começam com '_')."""
    return {k: v for k, v in d.items() if not k.startswith("_")}


def salvar_tabelas(dados: DadosPreparados, sim: dict, out: dict, grp: dict, evo: dict) -> None:
    r = cfg.DIR_RESULTADOS
    r.mkdir(parents=True, exist_ok=True)

    dados.proporcoes.to_csv(r / "proporcoes_por_causa.csv", index=False)
    dados.tabela_orange.save(str(r / "dados_padronizados_1990_2019.tab"))  # abre no Orange Canvas
    sim["_vizinhos"].to_csv(r / "vizinhos_mais_proximos_2019.csv", index=False)
    sim["_D_euc"].round(3).to_csv(r / "matriz_distancia_euclidiana_2019.csv")
    out["_extremos"].to_csv(r / "valores_extremos_zscore_2019.csv", index=False)
    out["_dist_media"].round(3).to_csv(r / "distancia_ao_perfil_medio_2019.csv")
    grp["_atribuicao"].to_csv(r / "grupos_por_pais_ano.csv", index=False)
    evo["_transicoes"].to_csv(r / "transicoes_grupos_1990_2019.csv")
    evo["_deslocamento"].round(3).to_csv(r / "deslocamento_1990_2019.csv")

    with open(r / "relatorio_preparacao.json", "w", encoding="utf-8") as f:
        json.dump(dados.relatorio, f, ensure_ascii=False, indent=2, default=str)


def montar_resumo(dados: DadosPreparados, sim: dict, out: dict, grp: dict, evo: dict) -> dict:
    rel = dados.relatorio
    sel = rel["selecao_atributos"]
    resumo = {
        "contexto": {
            "dataset": "Annual deaths by cause (Our World in Data / IHME Global Burden of Disease 2019), via Kaggle",
            "unidade_de_analise": "país-ano; cada país é descrito pela PROPORÇÃO das suas mortes em cada causa",
            "anos_comparados": [cfg.ANO_INICIAL, cfg.ANO_FINAL],
            "paises_analisados": rel["selecao_registros"]["paises_mantidos"],
            "observacao_importante": (
                "As proporções indicam a COMPOSIÇÃO das mortes, não a taxa de mortalidade. "
                "Um aumento na participação de uma causa pode ocorrer porque outras causas diminuíram."
            ),
        },
        "preparacao": {
            "removidos": {
                "agregados_regionais_e_historicos": len(rel["selecao_registros"]["removidos_agregados_regionais"]),
                "territorios_com_serie_incompleta": len(rel["selecao_registros"]["removidos_serie_incompleta_ou_ausentes"]),
                f"paises_com_menos_de_{cfg.MIN_MORTES_ANO}_mortes_por_ano": len(rel["selecao_registros"]["removidos_poucas_mortes"]),
            },
            "colunas_removidas": {
                "terrorismo": "60% ausente e já incluído em 'conflitos e terrorismo'",
                "desnutricao_proteico_calorica": "subcategoria de 'deficiências nutricionais' (r = 0,997)",
                "baixa_participacao_media_<0,2%": [cfg.nome(c) for c in sel["descartadas_baixa_participacao"]],
                "redundantes_correlacao_>0,9": [
                    f"{cfg.nome(p['descartada'])} (r = {p['r']} com "
                    f"{cfg.nome([c for c in p['par'] if c != p['descartada']][0])})"
                    for p in sel["pares_alta_correlacao"]
                ],
            },
            "n_atributos_usados": len(dados.atributos),
            "transformacao": "raiz quadrada da proporção + padronização z-score",
        },
        "agrupamento": {
            "metodo": "k-means sobre os perfis de 1990 e 2019 juntos",
            "silhueta_por_k": grp["silhueta_por_k"],
            "k_escolhido": grp["k_escolhido"],
            "concordancia_com_hierarquico_ward_ARI": grp["ari_kmeans_vs_hierarquico_ward"],
            "grupos": grp["perfis"],
            "pca": {
                "variancia_explicada_pc1_pc2": grp["pca_variancia_explicada"],
                "cargas_extremas_pc1": grp["pca_cargas_pc1"],
            },
        },
        "similaridade_2019": {
            "metrica": "distância euclidiana (com conferência pela distância de cosseno)",
            "pares_mais_semelhantes": sim["pares_mais_semelhantes"][:8],
            "pares_mais_diferentes": sim["pares_mais_diferentes"][:3],
            "5_vizinhos_mais_proximos": sim["vizinhos_paises_referencia"],
            "correlacao_spearman_euclidiana_vs_cosseno": sim["spearman_euclidiana_vs_cosseno"],
        },
        "outliers_2019": {
            "criterio": out["criterio_distancia"] + "; confirmado com Isolation Forest",
            "paises": out["outliers"],
            "isolation_forest_detectou": out["isolation_forest"],
            "causas_com_mais_outliers_IQR": out["causas_com_mais_outliers_iqr"],
        },
        "evolucao_1990_2019": _publico(evo),
    }
    with open(cfg.DIR_RESULTADOS / "resumo_para_llm.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)
    return resumo
