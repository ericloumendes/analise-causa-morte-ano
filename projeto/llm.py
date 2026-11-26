"""Etapa 6 - Interpretação dos resultados por uma LLM (Claude, via API da Anthropic).

A LLM recebe APENAS o resumo agregado produzido pelo código (resultados/resumo_para_llm.json),
nunca o CSV. A chave da API é lida da variável de ambiente ANTHROPIC_API_KEY (arquivo .env),
e nunca é gravada no código.
"""

import json
import re

from . import config as cfg

SISTEMA = (
    "Você é um analista de saúde pública que ajuda um estudante de Mineração de Dados a "
    "interpretar resultados já calculados por um programa em Python. Você não refaz a análise: "
    "apenas interpreta o que foi fornecido."
)

INSTRUCOES = """\
Você receberá, em JSON, os resultados de uma análise de Mineração de Dados sobre a composição das
causas de morte em países do mundo (1990 e 2019). Cada país foi descrito pela proporção das suas mortes
em cada causa; os países foram agrupados (k-means), comparados por distância euclidiana e avaliados
quanto a outliers (distância ao perfil médio + Isolation Forest).

REGRAS
1. Use somente os números e países presentes no JSON. Não invente valores, taxas ou rankings.
2. Sempre que trouxer conhecimento externo para explicar um resultado (ex.: guerras, epidemias,
   políticas de saúde), marque a frase com "(hipótese)". Separe claramente o que os dados mostram do
   que é explicação plausível.
3. Lembre que proporções descrevem a composição das mortes, não o risco de morrer.
4. Se algo no resultado parecer estranho ou frágil, diga isso.

FORMATO DA RESPOSTA (Markdown, em português, no máximo ~900 palavras)
## 1. Visão geral (3 a 4 frases)
## 2. Os grupos de países: dê um nome curto a cada grupo, descreva seu perfil com os números
   fornecidos e sugira explicações.
## 3. Países mais semelhantes: comente os pares e os vizinhos mais próximos que chamam atenção.
## 4. Outliers: para cada país atípico, o que o diferencia e uma explicação plausível.
## 5. Evolução 1990-2019: o que mudou e o que isso indica.
## 6. Limitações desta análise (3 a 5 itens).
## 7. Perguntas para investigar depois (2 a 3 itens).

RESULTADOS (JSON):
"""


def montar_prompt(resumo: dict) -> str:
    return INSTRUCOES + json.dumps(resumo, ensure_ascii=False, indent=1)


def chamar_llm(prompt: str) -> tuple[str, dict]:
    """Envia o prompt ao Claude e devolve (texto, metadados)."""
    import anthropic

    client = anthropic.Anthropic()  # lê ANTHROPIC_API_KEY do ambiente
    resposta = client.beta.messages.create(
        model=cfg.MODELO_LLM,
        max_tokens=16000,
        system=SISTEMA,
        messages=[{"role": "user", "content": prompt}],
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        # Se o modelo principal recusar a requisição, a própria API refaz com um modelo alternativo.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resposta.stop_reason == "refusal":
        raise RuntimeError(f"A LLM recusou a requisição: {resposta.stop_details}")

    texto = "".join(b.text for b in resposta.content if b.type == "text")
    meta = {
        "modelo": resposta.model,
        "stop_reason": resposta.stop_reason,
        "tokens_entrada": resposta.usage.input_tokens,
        "tokens_saida": resposta.usage.output_tokens,
        "request_id": resposta._request_id,
    }
    return texto, meta


# --------------------------------------------------------------------------- avaliação crítica
def _numeros(obj) -> set:
    """Todos os números presentes no resumo (incluindo dentro de strings)."""
    achados = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            achados |= _numeros(k) | _numeros(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            achados |= _numeros(v)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        achados.add(round(float(obj), 2))
        achados.add(round(float(obj) * 100, 1))  # 0.41 -> 41%
    elif isinstance(obj, str):
        for n in re.findall(r"\d+(?:[.,]\d+)?", obj):
            achados.add(round(float(n.replace(",", ".")), 2))
    return achados


def verificar_resposta(resposta: str, resumo: dict, todos_paises: list) -> dict:
    """Checagem automática simples: a LLM citou números ou países que não estavam no resumo?"""
    conhecidos = _numeros(resumo)
    texto_sem_titulos = re.sub(r"^#+ .*$", "", resposta, flags=re.M)
    citados = re.findall(r"(?<![\w.])\d+(?:[.,]\d+)?(?![\w])", texto_sem_titulos)

    nao_encontrados = []
    for n in citados:
        v = float(n.replace(",", "."))
        if v in (1990, 2019) or (v.is_integer() and v <= 10):  # anos e numerações/contagens pequenas
            continue
        if not any(abs(v - c) <= 0.051 for c in conhecidos):
            nao_encontrados.append(n)

    resumo_txt = json.dumps(resumo, ensure_ascii=False)
    paises_citados = sorted({p for p in todos_paises if re.search(rf"\b{re.escape(p)}\b", resposta)})
    paises_fora = [p for p in paises_citados if p not in resumo_txt]

    return {
        "numeros_citados": len(citados),
        "numeros_nao_encontrados_no_resumo": sorted(set(nao_encontrados)),
        "paises_citados": len(paises_citados),
        "paises_citados_fora_do_resumo": paises_fora,
        "marcacoes_de_hipotese": len(re.findall(r"\(hip[óo]tese\)", resposta, flags=re.I)),
    }
