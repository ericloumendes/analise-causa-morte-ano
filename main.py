"""Projeto Final - Mineração de Dados com apoio de LLM via API.

Perfis globais de mortalidade: similaridade e outliers entre países a partir das causas de morte (1990-2019).

Uso:
    uv run main.py            # pipeline completo (precisa de ANTHROPIC_API_KEY no .env)
    uv run main.py --sem-llm  # só a mineração; o prompt fica salvo para envio posterior
"""

import argparse
import json
import sys

from dotenv import load_dotenv

from projeto import config as cfg
from projeto import graficos, llm, mineracao, resumo
from projeto.dados import carregar_dataset
from projeto.preparacao import preparar

sys.stdout.reconfigure(encoding="utf-8")


def titulo(t):
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sem-llm", action="store_true", help="não chama a API da LLM")
    args = parser.parse_args()
    load_dotenv()
    cfg.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    # 1-2. Dados e entendimento ------------------------------------------------------------
    titulo("1. Dataset (Kaggle) e entendimento")
    bruto = carregar_dataset()
    dados = preparar(bruto)
    ent = dados.relatorio["entendimento"]
    print(f"Registros: {ent['registros']} | colunas: {ent['colunas']} | anos {ent['anos'][0]}-{ent['anos'][1]}")
    print(f"Duplicados país/ano: {ent['duplicados_pais_ano']} | sem código ISO: {ent['registros_sem_codigo_iso']}"
          f" | código OWID: {ent['registros_codigo_owid']}")
    print("Ausentes (%):", {k: v for k, v in ent["ausentes_pct_por_coluna"].items() if v > 6.1} or "-",
          "| demais causas: ~6%")

    # 3. Preparação -------------------------------------------------------------------------
    titulo("2. Preparação")
    sr, sa = dados.relatorio["selecao_registros"], dados.relatorio["selecao_atributos"]
    print(f"Agregados regionais/históricos removidos: {len(sr['removidos_agregados_regionais'])}")
    print(f"Territórios com série incompleta removidos: {sr['removidos_serie_incompleta_ou_ausentes']}")
    print(f"Países com < {cfg.MIN_MORTES_ANO} mortes/ano removidos ({len(sr['removidos_poucas_mortes'])}): "
          f"{', '.join(sr['removidos_poucas_mortes'])}")
    print(f"Países analisados: {sr['paises_mantidos']}")
    print("Subcategorias removidas:", json.dumps(dados.relatorio["subcategorias"], ensure_ascii=False))
    print("Causas com participação média < 0,2% removidas:",
          [cfg.nome(c) for c in sa["descartadas_baixa_participacao"]])
    print("Pares com |r| > 0,9:", sa["pares_alta_correlacao"] or "nenhum",
          "| maiores correlações:", [(cfg.nome(p["par"][0]), cfg.nome(p["par"][1]), p["r"]) for p in sa["maiores_correlacoes"][:3]])
    print(f"Atributos finais ({len(dados.atributos)}):", ", ".join(cfg.nome(c) for c in dados.atributos))
    tr = dados.relatorio["transformacao"]
    print(f"Transformação: {tr['metodo']}")
    print("Assimetria antes -> depois:",
          {cfg.nome(k): f"{v} -> {tr['assimetria_depois_top5'][k]}" for k, v in tr["assimetria_antes_top5"].items()})

    # 4. Mineração --------------------------------------------------------------------------
    titulo("3. Similaridade e distância (2019)")
    sim = mineracao.similaridade(dados)
    for p in sim["pares_mais_semelhantes"][:5]:
        print(f"  {p['pais_a']:<14} ↔ {p['pais_b']:<14} d = {p['distancia']}")
    for pais, viz in sim["vizinhos_paises_referencia"].items():
        print(f"  {pais:<14} → {', '.join(viz)}")
    print(f"Spearman(euclidiana, cosseno) = {sim['spearman_euclidiana_vs_cosseno']}; "
          f"sobreposição média dos 5-NN = {sim['sobreposicao_media_knn_euclidiana_cosseno']:.0%}")

    titulo("4. Outliers (2019)")
    out = mineracao.outliers(dados)
    for o in out["outliers"]:
        c = o["causas_que_mais_diferenciam"][0]
        flag = "IF" if o["tambem_isolation_forest"] else "  "
        print(f"  {flag} {o['pais']:<26} d = {o['distancia_ao_perfil_medio']:>5} | {c['causa']}: "
              f"{c['participacao_pct']}% (mediana {c['mediana_global_pct']}%)")
    print(f"Isolation Forest: {out['isolation_forest']} | concordância: {out['concordancia_top_distancia_vs_iforest']}")

    titulo("5. Agrupamento (k-means + Ward) e PCA")
    grp = mineracao.agrupamento(dados)
    print("Silhueta por k:", grp["silhueta_por_k"])
    print(f"k escolhido: {grp['k_escolhido']} | ARI k-means vs. Ward: {grp['ari_kmeans_vs_hierarquico_ward']}")
    for p in grp["perfis"]:
        print(f"  Grupo {p['grupo']} (1990: {p['n_1990']}, 2019: {p['n_2019']}) {p['grandes_grupos_pct']}")
        print(f"     acima da média: {', '.join(p['causas_acima_da_media'])}")

    titulo("6. Evolução 1990 → 2019")
    evo = mineracao.evolucao(dados, grp)
    print(evo["_transicoes"].to_string())
    print(f"Países que mudaram de grupo: {evo['paises_que_mudaram_de_grupo']} de {evo['total_paises']}")
    print("Mediana global:", evo["grandes_grupos_mediana_global"])

    # 5. Resultado estruturado --------------------------------------------------------------
    resumo.salvar_tabelas(dados, sim, out, grp, evo)
    res = resumo.montar_resumo(dados, sim, out, grp, evo)
    figs = graficos.gerar_todos(grp, out, evo, dados.atributos)
    print(f"\nTabelas e {len(figs)} gráficos salvos em {cfg.DIR_RESULTADOS}")

    # 6. LLM --------------------------------------------------------------------------------
    titulo("7. Interpretação pela LLM")
    prompt = llm.montar_prompt(res)
    (cfg.DIR_RESULTADOS / "prompt_llm.txt").write_text(llm.SISTEMA + "\n\n" + prompt, encoding="utf-8")
    print(f"Prompt salvo ({len(prompt):,} caracteres) em resultados/prompt_llm.txt")

    if args.sem_llm:
        print("--sem-llm: chamada à API não realizada.")
        return
    try:
        texto, meta = llm.chamar_llm(prompt)
    except Exception as e:  # sem chave, sem rede etc.: a mineração continua válida
        print(f"Não foi possível chamar a LLM ({type(e).__name__}: {e}).")
        print("Configure ANTHROPIC_API_KEY no arquivo .env e rode novamente.")
        return

    cab = f"<!-- modelo: {meta['modelo']} | tokens: {meta['tokens_entrada']} entrada / {meta['tokens_saida']} saída -->\n\n"
    (cfg.DIR_RESULTADOS / "resposta_llm.md").write_text(cab + texto, encoding="utf-8")
    print(texto)

    verif = llm.verificar_resposta(texto, res, sorted(dados.proporcoes.country.unique()))
    with open(cfg.DIR_RESULTADOS / "verificacao_resposta_llm.json", "w", encoding="utf-8") as f:
        json.dump(verif, f, ensure_ascii=False, indent=2)
    titulo("8. Verificação automática da resposta")
    print(json.dumps(verif, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
