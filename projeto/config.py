"""Configurações gerais do projeto: caminhos, parâmetros e dicionários de causas."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_DADOS = RAIZ / "data"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_GRAFICOS = DIR_RESULTADOS / "graficos"

# Dataset no Kaggle (fonte original: Our World in Data / IHME - Global Burden of Disease 2019)
KAGGLE_DATASET = "madhurpant/world-deaths-and-causes-1990-2019"
ARQUIVO_CSV = "annual_deaths_by_causes.csv"

ANO_INICIAL = 1990
ANO_FINAL = 2019
SEMENTE = 42

# Países com poucas mortes geram proporções instáveis (ex.: Tokelau tem 9 mortes/ano,
# então 1 morte = 11% do total). Exige-se este mínimo em 1990 E em 2019.
MIN_MORTES_ANO = 1000

# Seleção de atributos
LIMIAR_PARTICIPACAO_MEDIA = 0.002  # causas com participação média < 0,2% das mortes são descartadas
LIMIAR_CORRELACAO = 0.90           # pares de causas com |r| > 0,9 são considerados redundantes

# Agrupamento: k escolhido pelo maior coeficiente de silhueta dentro deste intervalo
K_MIN, K_MAX = 3, 8

# Outliers
LIMIAR_Z = 3.0            # |z| > 3 em uma causa = valor extremo naquela causa
CONTAMINACAO_IFOREST = 0.05
TOP_OUTLIERS = 12

# LLM
MODELO_LLM = "claude-opus-5-5"

# Colunas que são SUBCATEGORIAS de outras colunas na hierarquia do GBD.
# Se forem mantidas, as mesmas mortes são contadas duas vezes no total.
SUBCATEGORIAS_REDUNDANTES = {
    "terrorism": "conflict_and_terrorism",
    "protein_energy_malnutrition": "nutritional_deficiency",
}

NOMES_CAUSAS = {
    "meningitis": "Meningite",
    "alzheimer's_diesease": "Alzheimer e demências",
    "parkinson's_disease": "Parkinson",
    "nutritional_deficiency": "Deficiências nutricionais",
    "malaria": "Malária",
    "drowning": "Afogamento",
    "interpersonal_violence": "Violência interpessoal",
    "maternal_disorders": "Transtornos maternos",
    "hiv/aids": "HIV/AIDS",
    "drug_use_disorders": "Uso de drogas",
    "tuberculosis": "Tuberculose",
    "cardiovascular_diseases": "Doenças cardiovasculares",
    "lower_respiratory_infections": "Infecções respiratórias inferiores",
    "neonatal_disorders": "Transtornos neonatais",
    "alcohol_use_disorders": "Uso de álcool",
    "self_harm": "Suicídio/autolesão",
    "exposure_to_forces_of_nature": "Desastres naturais",
    "diarrheal_diseases": "Doenças diarreicas",
    "environmental_heat_and_cold_exposure": "Exposição a calor/frio",
    "neoplasms": "Câncer (neoplasias)",
    "conflict_and_terrorism": "Conflitos e terrorismo",
    "diabetes_mellitus": "Diabetes",
    "chronic_kidney_disease": "Doença renal crônica",
    "poisonings": "Envenenamentos",
    "protein_energy_malnutrition": "Desnutrição proteico-calórica",
    "terrorism": "Terrorismo",
    "road_injuries": "Acidentes de trânsito",
    "chronic_respiratory_diseases": "Doenças respiratórias crônicas",
    "chronic_liver_diseases": "Doenças hepáticas crônicas",
    "digestive_diseases": "Doenças digestivas",
    "fire_heat_hot_substance": "Queimaduras/fogo",
    "acute_hepatitis": "Hepatite aguda",
}

# Grandes grupos de causas, seguindo o nível 1 da classificação do GBD.
GRUPOS_CAUSAS = {
    "cronicas": [
        "alzheimer's_diesease", "parkinson's_disease", "drug_use_disorders",
        "alcohol_use_disorders", "cardiovascular_diseases", "neoplasms",
        "diabetes_mellitus", "chronic_kidney_disease", "chronic_respiratory_diseases",
        "chronic_liver_diseases", "digestive_diseases",
    ],
    "infecciosas_maternas_neonatais_nutricionais": [
        "meningitis", "nutritional_deficiency", "malaria", "maternal_disorders",
        "hiv/aids", "tuberculosis", "lower_respiratory_infections",
        "neonatal_disorders", "diarrheal_diseases", "acute_hepatitis",
    ],
    "causas_externas": [
        "drowning", "interpersonal_violence", "self_harm",
        "exposure_to_forces_of_nature", "environmental_heat_and_cold_exposure",
        "conflict_and_terrorism", "poisonings", "road_injuries",
        "fire_heat_hot_substance",
    ],
}

NOMES_GRUPOS = {
    "cronicas": "Doenças crônicas",
    "infecciosas_maternas_neonatais_nutricionais": "Infecciosas/maternas/neonatais/nutricionais",
    "causas_externas": "Causas externas",
}


def nome(causa: str) -> str:
    return NOMES_CAUSAS.get(causa, causa)
