# Projeto ROBRUN — Análise de Aleatoriedade, Viés de Apostas e Modelos Preditivos com IA

Projeto acadêmico em Python para coleta passiva de dados da roleta do jogo **ROBRUN**, análise estatística de aleatoriedade/viés e avaliação de modelos de Machine Learning em séries temporais estocásticas.

## Hipóteses de Estudo
- **$H_0$ (Hipótese Nula):** A roleta é justa e cada giro é estatisticamente independente do histórico e das apostas feitas na mesa.
- **$H_1$ (Hipótese Alternativa):** Existe padrão sequencial ou ajuste de probabilidade conforme o volume/posição das apostas.

## Estrutura do Projeto
```text
projeto-robrun/
├── config/
│   └── rois.json                  # Regiões da tela (losango, aposta total e mesa)
├── data/
│   ├── giros.csv                  # Histórico coletado do jogo
│   └── capturas/                  # Prints da mesa antes do giro e recortes do resultado
├── outputs/
│   └── graficos/                  # Gráficos gerados para o relatório acadêmico
├── src/
│   ├── roleta.py                  # Regras da Roleta Europeia e persistência em CSV
│   ├── calibrar_tela.py           # Calibração interativa das regiões da tela
│   ├── coletor_visual.py          # Coleta passiva (losango + aposta total + foto da mesa)
│   ├── coletor_manual.py          # Registro manual rápido via terminal
│   ├── simulador.py               # Gerador de dados sintéticos (controle justo e com viés)
│   ├── analise_estatistica.py     # Testes Qui-Quadrado, Runs, Autocorrelação e Binomial
│   └── modelos_ia.py              # Baseline, Markov, Regressão Logística, Random Forest e MLP
├── requirements.txt
└── README.md
```

## Instalação
Crie um ambiente virtual (recomendado) e instale as dependências:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Como Usar

### 1. Testar o OCR em um print salvo (opcional)
```powershell
python src/coletor_visual.py --test-image caminho/para/print_roleta.jpg
```

### 2. Calibrar as regiões da tela (se necessário)
Com o ROBRUN aberto na tela da roleta/mesa:
```powershell
python src/calibrar_tela.py
```

### 3. Iniciar a coleta automática passiva
Deixe o script rodando no terminal enquanto joga (ou em modo experimento controlado informando sua aposta):
```powershell
python src/coletor_visual.py
# Ou informando um alvo fixo de experimento:
python src/coletor_visual.py --alvo vermelho --valor 5000
```
O coletor salva automaticamente:
- o número sorteado e a cor (validados pelo losango);
- o valor de **Aposta total** da mesa;
- uma imagem da **mesa de apostas logo antes do giro** (`data/capturas/mesa_XXXX.jpg`), preservando todas as fichas dos jogadores para análises futuras.

### 4. Registro manual (alternativa rápida)
```powershell
python src/coletor_manual.py
```

### 5. Rodar testes com dados simulados (controle negativo e positivo)
```powershell
python src/simulador.py
python src/analise_estatistica.py --csv data/giros_simulados_justo.csv
python src/analise_estatistica.py --csv data/giros_simulados_vies.csv
```

### 6. Rodar a análise estatística e os modelos de IA nos dados reais
```powershell
python src/analise_estatistica.py --csv data/giros.csv
python src/modelos_ia.py --csv data/giros.csv
```
