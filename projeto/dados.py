"""Etapa 1 - Obtenção dos dados via Kaggle (kagglehub)."""

import shutil
from pathlib import Path

import pandas as pd

from .config import ARQUIVO_CSV, DIR_DADOS, KAGGLE_DATASET


def baixar_dataset(forcar: bool = False) -> Path:
    """Baixa o CSV do Kaggle e copia para ./data. Dataset público: não exige login."""
    destino = DIR_DADOS / ARQUIVO_CSV
    if destino.exists() and not forcar:
        return destino

    import kagglehub

    pasta = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    DIR_DADOS.mkdir(parents=True, exist_ok=True)
    shutil.copy(pasta / ARQUIVO_CSV, destino)
    return destino


def carregar_dataset() -> pd.DataFrame:
    return pd.read_csv(baixar_dataset())
