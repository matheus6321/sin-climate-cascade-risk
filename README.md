# Multi-Hazard Climate Physical Risk & Cascading Failure Framework (SIN)

**Avaliação de Risco Físico Climático Multi-Hazard e Dinâmica de Falhas em Cascata no Sistema Interligado Nacional (SIN): Modelagem Estocástica de Eventos Compostos e Transição de Fase Topológica sob Cenário SSP5-8.5 (2000–2100)**

**Autores:** Matheus L. F. Ribeiro & Gabriela Victória — Departamento de Física, Universidade Federal de Minas Gerais (UFMG)

---

## Visão Geral

Este repositório reúne o código em Python do estudo sobre **risco físico climático composto (*multi-hazard*)** e **falhas em cascata** no **Sistema Interligado Nacional (SIN)** brasileiro (**43 nós críticos** entre usinas hidrelétricas e subestações, conectados por **59 linhas de transmissão**).

O pipeline integra:
1. **Projeções Climáticas Contínuas (CMIP6 / CanESM5, 2000–2100):** Histórico (2000–2014) + cenário SSP5-8.5 (2015–2100).
2. **Extremos Compostos:** Ondas de calor, precipitação intensa e Índice de Sinergia Multi-Hazard ($\text{IHSH}$).
3. **Processo Estocástico de Ornstein-Uhlenbeck (OU):** Simulação de Monte Carlo ($N = 200$) com persistência térmica diária.
4. **Cascata com Proteção Operativa (ONS/ERAC):** Margem térmica de emergência de **120%**, amortecimento por ilhamento controlado ($\alpha = 0{,}25$) e recomposição diária.
5. **Transição de Fase Topológica:** Mapeamento do limiar crítico de colapso no espaço $(\text{decay}, \text{scale})$.

---

## Topologia do Sistema Interligado Nacional (SIN)

<p align="center">
  <img src="outputs/figures/rede_nacional_completa.png" alt="Topologia Expandida do SIN" width="650"/>
</p>

---

## Principais Resultados (2000–2100)

| Métrica / Parâmetro | Valor Obtido | Interpretação |
| :--- | :---: | :--- |
| **Probabilidade — Ondas de Calor** | $0{,}6943$ | $69{,}43\%$ dos dias excedem o percentil 90 histórico |
| **Probabilidade — Precipitação Intensa** | $0{,}0428$ | $4{,}28\%$ dos dias excedem o percentil 95 histórico |
| **Probabilidade Conjunta Diária** | $0{,}0234$ | Coocorrência simultânea no mesmo dia |
| **Índice de Sinergia ($\text{IHSH}$)** | $0{,}79\; [0{,}78;\, 0{,}80]$ | O risco dominante vem da **persistência de calor**, não da chuva simultânea |
| **Parâmetros Calibrados (SIN)** | $\alpha = 0{,}25,\; \text{scale} = 52{,}0,\; \text{decay} = 0{,}60$ | Margem térmica de $120\%$ + ilhamento ERAC |
| **Falhas no Histórico (2000–2014)** | $0 \text{ a } 3 \text{ dias/ano}$ | Alta estabilidade operativa |
| **Falhas no SSP5-8.5 (2060–2100)** | $6 \text{ a } 15 \text{ dias/ano}$ | Degradação progressiva por ondas de calor |
| **Severidade Máxima Anual** | $2{,}3\% \text{ a } 14{,}0\%$ ($1 \text{ a } 6 \text{ nós}$) | Blecautes regionais sem apagão nacional |
| **Transição de Fase Crítica** | $\text{scale} > 135,\; \text{decay} \ge 0{,}50$ | Zona supercrítica ($> 50\%$ da rede falhada) |

---

## Gráficos Principais

<p align="center">
  <img src="outputs/figures/CanESM5_continuous/hazard_dependence_continuous.png" alt="Dependência Multi-Hazard" width="48%"/>
  <img src="outputs/figures/CanESM5_continuous/annual_days_failure_continuous.png" alt="Dias Anuais com Falha" width="48%"/>
</p>
<p align="center">
  <img src="outputs/figures/CanESM5_continuous/transition_curve.png" alt="Curva de Transição de Fase" width="48%"/>
  <img src="outputs/figures/CanESM5_continuous/sensitivity.png" alt="Análise de Sensibilidade" width="48%"/>
</p>

---

## Estrutura das Pastas

* `00_config_dados/` — Carregamento CMIP6 e rede do SIN (43 nós, 59 arestas)
* `01_preprocessamento/` — Limpeza e alinhamento contínuo (2000–2100)
* `02_hazards/` — Ondas de calor, chuva extrema e IHSH
* `03_estocastico/` — Calibração espacial de Ornstein-Uhlenbeck (OU)
* `04_estresse/` — Estresse composto e memória térmica
* `05_cascata/` — Cascata com proteção ERAC, varredura paramétrica e vídeo MP4
* `06_risco_validacao/` — Monte Carlo ($N=200$) e gráficos finais
* `dados_reais/` — Coordenadas e capacidades (`nos.csv` e `arestas.csv`)
* `outputs/` — Figuras e tabelas CSV geradas
