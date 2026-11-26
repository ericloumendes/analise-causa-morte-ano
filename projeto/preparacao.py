"""Etapas 2 e 3 - Entendimento e preparação dos dados.

- qualidade dos dados (ausentes, duplicidades, registros que não são países)
- remoção de colunas redundantes/ausentes
- engenharia de atributos (proporção de mortes por causa + grandes grupos)
- seleção de atributos (participação média e correlação)
- transformação (raiz quadrada + padronização z-score com Orange)
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from Orange.data import ContinuousVariable, Domain, StringVariable, Table
from Orange.preprocess import Normalize

from . import config as cfg

ID_COLS = ["country", "code", "year"]


@dataclass
class DadosPreparados:
    contagens: pd.DataFrame        # países x anos, número absoluto de mortes (todas as causas válidas)
    proporcoes: pd.DataFrame       # mesma chave, participação de cada causa no total (0-1)
    grupos: pd.DataFrame           # participação dos 3 grandes grupos de causas
    atributos: list                # causas selecionadas para o cálculo de distâncias
    tabela_orange: Table           # 1990 + 2019, atributos transformados e padronizados
    chave: pd.DataFrame            # (country, code, year) alinhado às linhas de tabela_orange
    relatorio: dict = field(default_factory=dict)


def entender(df: pd.DataFrame) -> dict:
    causas = [c for c in df.columns if c not in ID_COLS]
    ausentes = (df.isna().mean() * 100).round(1)
    return {
        "registros": int(df.shape[0]),
        "colunas": int(df.shape[1]),
        "colunas_de_causa": len(causas),
        "anos": [int(df.year.min()), int(df.year.max())],
        "entidades_distintas": int(df.country.nunique()),
        "duplicados_pais_ano": int(df.duplicated(["country", "year"]).sum()),
        "ausentes_pct_por_coluna": ausentes[ausentes > 0].to_dict(),
        "registros_sem_codigo_iso": int(df.code.isna().sum()),
        "registros_codigo_owid": int(df.code.fillna("").str.startswith("OWID").sum()),
    }


def _correlacao_subcategorias(df: pd.DataFrame) -> dict:
    """Mostra que as subcategorias são praticamente idênticas à categoria-mãe."""
    out = {}
    for sub, mae in cfg.SUBCATEGORIAS_REDUNDANTES.items():
        par = df[[sub, mae]].dropna()
        out[sub] = {
            "categoria_mae": mae,
            "correlacao": round(float(par[sub].corr(par[mae])), 4),
            "sub_maior_que_mae_pct": round(float((par[sub] > par[mae] + 1e-9).mean() * 100), 2),
        }
    return out


def selecionar_paises(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n_anos = cfg.ANO_FINAL - cfg.ANO_INICIAL + 1
    eh_pais = df.code.notna() & ~df.code.fillna("").str.startswith("OWID")
    paises = df[eh_pais].copy()

    causas = [c for c in paises.columns if c not in ID_COLS]
    completo = paises.groupby("country")[causas].transform(lambda s: s.notna().all()).all(axis=1)
    serie_cheia = paises.groupby("country").year.transform("count") == n_anos
    manter = completo & serie_cheia

    total = paises[causas].sum(axis=1)
    anos_ref = paises.year.isin([cfg.ANO_INICIAL, cfg.ANO_FINAL])
    minimo = total.where(anos_ref).groupby(paises.country).transform("min")
    grande_o_bastante = minimo >= cfg.MIN_MORTES_ANO

    info = {
        "removidos_agregados_regionais": sorted(df[~eh_pais].country.unique().tolist()),
        "removidos_serie_incompleta_ou_ausentes": sorted(paises[~manter].country.unique().tolist()),
        "removidos_poucas_mortes": sorted(paises[manter & ~grande_o_bastante].country.unique().tolist()),
        "paises_mantidos": int(paises[manter & grande_o_bastante].country.nunique()),
    }
    return paises[manter & grande_o_bastante].reset_index(drop=True), info


def selecionar_atributos(prop: pd.DataFrame, causas: list) -> tuple[list, dict]:
    media = prop[causas].mean()
    pouco_informativas = media[media < cfg.LIMIAR_PARTICIPACAO_MEDIA].index.tolist()
    restantes = [c for c in causas if c not in pouco_informativas]

    corr = prop[restantes].corr().abs()
    redundantes, pares = [], []
    for i, a in enumerate(restantes):
        for b in restantes[i + 1:]:
            if corr.loc[a, b] > cfg.LIMIAR_CORRELACAO:
                descartar = a if media[a] < media[b] else b
                pares.append({"par": [a, b], "r": round(float(corr.loc[a, b]), 3), "descartada": descartar})
                redundantes.append(descartar)
    selecionadas = [c for c in restantes if c not in set(redundantes)]

    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().sort_values(ascending=False)
    info = {
        "participacao_media_pct": (media * 100).round(3).sort_values().to_dict(),
        "descartadas_baixa_participacao": pouco_informativas,
        "pares_alta_correlacao": pares,
        "maiores_correlacoes": [
            {"par": [a, b], "r": round(float(r), 3)} for (a, b), r in upper.head(5).items()
        ],
        "atributos_selecionados": selecionadas,
    }
    return selecionadas, info


def para_orange(valores: pd.DataFrame, chave: pd.DataFrame) -> Table:
    dominio = Domain(
        [ContinuousVariable(c) for c in valores.columns],
        metas=[StringVariable("pais"), StringVariable("code"), StringVariable("ano")],
    )
    metas = np.column_stack([chave.country, chave.code, chave.year.astype(str)]).astype(object)
    return Table.from_numpy(dominio, valores.to_numpy(float), metas=metas)


def preparar(df_bruto: pd.DataFrame) -> DadosPreparados:
    rel = {"entendimento": entender(df_bruto), "subcategorias": _correlacao_subcategorias(df_bruto)}

    # 1) Remove subcategorias (terrorism tem ~60% ausente e é parte de conflict_and_terrorism;
    #    protein_energy_malnutrition é parte de nutritional_deficiency): evita dupla contagem.
    df = df_bruto.drop(columns=list(cfg.SUBCATEGORIAS_REDUNDANTES))

    # 2) Mantém apenas países com série completa 1990-2019 e sem ausentes
    df, rel["selecao_registros"] = selecionar_paises(df)
    causas = [c for c in df.columns if c not in ID_COLS]

    # 3) Engenharia de atributos: proporção de cada causa no total de mortes do país-ano
    chave_all = df[ID_COLS]
    total = df[causas].sum(axis=1)
    prop = df[causas].div(total, axis=0)
    prop = pd.concat([chave_all, prop], axis=1)
    contagens = pd.concat([chave_all, df[causas], total.rename("total_mortes")], axis=1)

    grupos = chave_all.copy()
    for g, lista in cfg.GRUPOS_CAUSAS.items():
        grupos[g] = prop[lista].sum(axis=1)

    # 4) Seleção de atributos usando os dois anos analisados
    anos = prop[prop.year.isin([cfg.ANO_INICIAL, cfg.ANO_FINAL])].reset_index(drop=True)
    atributos, rel["selecao_atributos"] = selecionar_atributos(anos, causas)

    # 5) Transformação: raiz quadrada (reduz a assimetria das causas raras/explosivas)
    #    seguida de padronização z-score (Orange), para que cada causa pese igual na distância.
    chave = anos[ID_COLS]
    transformado = np.sqrt(anos[atributos])
    tabela = para_orange(transformado, chave)
    tabela = Normalize(norm_type=Normalize.NormalizeBySD)(tabela)

    assimetria = anos[atributos].skew().sort_values(ascending=False)
    assim_sqrt = transformado.skew()
    rel["transformacao"] = {
        "metodo": "raiz quadrada da proporção + z-score (Orange Normalize, NormalizeBySD)",
        "assimetria_antes_top5": assimetria.head(5).round(2).to_dict(),
        "assimetria_depois_top5": assim_sqrt[assimetria.head(5).index].round(2).to_dict(),
        "linhas_tabela_orange": len(tabela),
    }

    return DadosPreparados(contagens, prop, grupos, atributos, tabela, chave.reset_index(drop=True), rel)
