# Artefatos de Coleta de Métricas — Aprendizado Federado Baseado em Blockchain (FLEX / FLEX-Block)

Este diretório reúne exclusivamente os scripts em Python utilizados para executar as simulações e coletar/calcular as métricas experimentais da monografia **"Aprendizado Federado Baseado em Blockchain: Impacto do Consenso no Consumo Energético e no Desempenho"** (UFPI/CSHNB), sem scripts de geração de gráficos.

## Conteúdo da Pasta

- `PoFL.py`: executa o treinamento federado descentralizado com o consenso *Proof-of-Federated-Learning* (`PoFLBlockchainPool`) sobre o *dataset* *Federated EMNIST* (`split="digits"`), coletando por rodada: acurácia, perda média (`CrossEntropyLoss`), tempo de execução (`time`), número de mineradores, quantidade de blocos na cadeia, limiar `minacc`, deriva de pesos (`weight_drift`), vazão acumulada (`blocks_per_sec`), energia estimada por rodada (`energy_round`) e energia acumulada (`energy_accumulated`). Gera `metrics_pofl_energy_tran2019.csv`.
- `PoW.py`: executa o mesmo fluxo federado com o consenso *Proof-of-Work* (`PoWBlockchainPool` com busca de *nonce* SHA-256 via `patched_consensus` e ajuste dinâmico de dificuldade `target_zeroes`), coletando as mesmas métricas por rodada. Gera `metrics_pow_energy_tran2019.csv`.
- `recalcular_energia.py`: realiza o pós-processamento analítico de energia e eficiência energética (`apj_per_kj`) a partir de `metrics_pow_energy.csv` e `metrics_pofl_energy.csv`, preservando os registros originais e gerando `metrics_pow_energy_tran2019.csv` e `metrics_pofl_energy_tran2019.csv`.
- `requirements.txt`: lista as dependências de execução e os *commits* exatos dos *frameworks* FLEX e FLEX-Block utilizados.

## Configuração Experimental Padrão nos Scripts

- **Conjunto de dados:** *Federated EMNIST* (`split="digits"`, distribuição *Non-IID* entre `3.579` clientes; imagens `28x28`, `10` classes, normalização `mean=0.5`, `std=0.5`).
- **Modelo neural (`SimpleNet`):** MLP (`784 -> 128 -> 10`) com `ReLU`, `log_softmax`, otimizador `Adam` (`lr=1e-3`) e função de perda `CrossEntropyLoss`.
- **Parâmetros federados e de consenso:** `1` época local (`batch_size=20` no treino, `batch_size=256` na avaliação), `10` rodadas globais, `20` clientes selecionados por rodada (`clients_train=20`), `QUANT_MINERS=10` no cenário-base (variado em `{10, 15, 20, 25, 30, 35}` na Campanha 2 de escalabilidade), `acc_target=0.6` (`minacc`) no PoFL e `target_zeroes=3` inicial no PoW.
- **Modelo analítico CMOS de energia (Tran et al., INFOCOM 2019):** `ALPHA_CMOS = 2e-28` (coeficiente efetivo `ALPHA_CMOS / 2 = 1e-28`), frequência nominal assumida `FREQ_HZ = 1.5e9` (`1,5 GHz`, `P = 0,3375 W` por minerador) e estimativa por rodada `E_round = P * elapsed_time * num_miners`.

## Instalação e Execução

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/FLEXible-FL/FLEXible.git@f70ce08
pip install git+https://github.com/FLEXible-FL/flex-block.git@de7f819
```

Execução das simulações de coleta de métricas:

```bash
python3 PoFL.py
python3 PoW.py
```

Para recalcular energia e ApJ sobre arquivos `metrics_pow_energy.csv` e `metrics_pofl_energy.csv` existentes no diretório:

```bash
python3 recalcular_energia.py
```
