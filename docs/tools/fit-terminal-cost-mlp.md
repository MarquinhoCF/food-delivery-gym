# Script `fit_terminal_cost_mlp`

Ajusta a MLP do custo terminal (13 features agregadas) a partir de `samples.npz`. O artefato `mlp_model.npz` é usado quando `terminal=mlp`. Grava `mlp_holdout.json` no mesmo corte de episódios da regressão linear.

```bash
python -m scripts.fit_terminal_cost_mlp [opções]
```

## Opções

As mesmas de [`fit_terminal_cost_linear`](fit-terminal-cost-linear.md).

## Exemplo

```bash
python -m scripts.fit_terminal_cost_mlp \
  --scenarios simple \
  --objectives 3 \
  --bases lowest \
  --cost-functions weighted_score
```

## Saída

```
data/terminal_cost/<scenario>/obj_<N>/<base_key>/
  mlp_model.npz
  mlp_holdout.json
```

Consulte também [fit_terminal_cost_linear](fit-terminal-cost-linear.md) e [compare_terminal_cost](compare-terminal-cost.md).
