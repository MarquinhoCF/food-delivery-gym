# Script `compare_terminal_cost`

Lê `linear_holdout.json` e `mlp_holdout.json` e monta a tabela de R², MSE e RMSE no holdout, com média e desvio do retorno nesse corte. Não treina.

```bash
python -m scripts.compare_terminal_cost [opções]
```

## Opções

As mesmas de [`fit_terminal_cost_linear`](fit-terminal-cost-linear.md).

## Exemplo

```bash
python -m scripts.compare_terminal_cost \
  --scenarios simple \
  --objectives 3 \
  --bases lowest \
  --cost-functions weighted_score
```

## Saída

Imprime a tabela no terminal e grava:

```
data/terminal_cost/comparison.csv
```

Colunas: `scenario`, `objective`, `base`, `n_train`, `n_test`, `y_mean_holdout`, `y_std_holdout`, `linear_r2_holdout`, `linear_mse_holdout`, `linear_rmse_holdout`, `mlp_r2_holdout`, `mlp_mse_holdout`, `mlp_rmse_holdout`.

`y_mean_holdout` e `y_std_holdout` vêm de `samples.npz`, no mesmo corte de episódios dos JSONs. RMSE é a raiz do MSE.

Consulte também [fit_terminal_cost_linear](fit-terminal-cost-linear.md) e [fit_terminal_cost_mlp](fit-terminal-cost-mlp.md).
