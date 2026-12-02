# Projeto: Avaliacao de Risco Fisico Climatico Multi-Hazard

Pipeline em 6 modulos.

## Modulos

| # | Pasta | Descricao |
|---|-------|-----------|
| 00 | `00_config_dados/`     | Configuracao + loader CMIP6 |
| 01 | `01_preprocessamento/` | Unidades, faltantes, bias correction |
| 02 | `02_hazards/`          | Heat waves, precipitacao, vento |
| 03 | `03_estocastico/`      | Processo OU + copulas |
| 04 | `04_estresse/`         | Hazards -> estresse operacional |
| 05 | `05_cascata/`          | Rede, falhas, propagacao |
| 06 | `06_risco_validacao/`  | Metricas, validacao, incerteza |

## Instalacao

    pip install -r requirements.txt

## Uso

    python -m 00_config_dados.run --test --verbose
    python -m 01_preprocessamento.run
    python -m 02_hazards.run
    python -m 03_estocastico.run
    python -m 04_estresse.run
    python -m 05_cascata.run
    python -m 06_risco_validacao.run

## Configuracao

Edite `00_config_dados/config.py` e ajuste `CMIP6_ROOT` com o caminho
da sua pasta de dados CMIP6.
