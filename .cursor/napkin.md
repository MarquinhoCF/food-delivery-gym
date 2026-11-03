# Napkin Runbook

## Curation Rules
- Re-prioritize on every read.
- Keep recurring, high-value notes only.
- Max 10 items per category.
- Each item includes date + "Do instead".

## Execution & Validation (Highest Priority)
1. **[2026-10-09] Pytest vive no venv local**
   Do instead: `./venv/bin/python -m pytest …` (não o `python` do pyenv global).

2. **[2026-10-16] Ajuste MCTS = Optuna biobjetivo no medium**
   Do instead: `./venv/bin/python -m scripts.tune_mcts_optuna` (NSGA-II, sementes pareadas, SQLite em `data/optuna/`). Joelho em `*_best.json`; reavaliar nos 3 cenários com o eval normal. Se o study antigo usava `iterations` categórico, apague o `.db` ou mude `--study-name` (agora é `iterations_rank`).

## Domain Behavior Guardrails
1. **[2026-11-03] Frente do obj. 3 no experimento exemplo**
   Do instead: simple/medium quem ganha é o rollout ∞ terminal 0 (route 9,8 mil / weighted 14,2 mil). No complex a frente é rollout weighted h5 linear (26,2 mil, ~3 min) empatado com MCTS de vários futuros (`hinf` o6 26,1 mil em 6,5 h; `d8` linear 24,6 mil e MLP 26,0 mil, ~1,6 h). Holdout da MLP sobe o R² (ponderado complex 0,78→0,90; rota complex 0,68→0,95), mas no rollout h5 o complex piora (ponderado 26,2→56,0 mil; rota 33,4→228 mil). Nos MCTS pareados a troca linear/MLP fica abaixo de 1 desvio. `d20` MLP complex 32,1 mil. Um futuro, d2 larga e `expansion_order=immediate` ficam fora. d15 maxexp2 tem a menor distância e pior entrega. Não cravar ranking dentro de ~1 erro padrão.

2. **[2026-10-30] Custo terminal: modos `0|linear|mlp`**
   Do instead: `terminal=linear` ou `terminal=mlp` (não `model` nem `drivers`); scripts `fit_terminal_cost_{linear,mlp}` + `compare_terminal_cost`; pastas `_tclinear|_tcmlp`.

3. **[2026-10-16] Clone: nunca compartilhar Map/RNG**
   Do instead: casca nova de `GridMap` (`_copy_map`); compartilhar só folhas imutáveis + config (`_IMMUTABLE_CONFIG_ATTRS`, `Catalog`). `rng` e `generated_points` sempre por ambiente. Reseed com `next_n`/`spawn(n)` (≡ `spawn(1)×n`); não trocar BitGenerator sem aceitar quebra de replicabilidade. `FoodDeliverySimpyEnv.step`: early-return se `env_mode is HYPOTHETICAL`.

4. **[2026-10-16] Resume de avaliação: seed por índice**
   Do instead: sempre `derive_episode_seeds(seed, num_runs)[i]` para o episódio `i`; checkpoint só confia na interseção csv∩npz com seed igual; `savez` atômico com sufixo `.writing.npz` (numpy acrescenta `.npz` se faltar).

5. **[2026-10-09] MCTS: ordem de expansão em `_order_untried_actions`**
   Do instead: `expansion_order=immediate` (C(S,x)+`pending`) ou `heuristic` (`ranked_actions` da base, expand sob demanda). Trocar proxy só nesse método.

6. **[2026-10-09] Novo hiperparâmetro MCTS: fio completo (catálogo/scripts/docs)**
   Do instead: espelhar `max_expanded_actions` / `expansion_order` — `MCTSVariantSpec`, `parse_mcts_cli`, `mcts_result_key` (sufixos `_maxexpK` / `_ordheur` só quando não-default), builder, extras, experiment YAML, helps e docs.

7. **[2026-10-09] `ranked_actions` só em bases com critério**
   Do instead: implementar em `nearest`/`lowest`/`random`; `first` não tem; `expansion_order=heuristic` + `first` deve falhar na CLI e no construtor.

8. **[2026-10-09] Proibido alterar testes existentes**
   Do instead: corrigir produção; testes novos são ok; pedir aprovação explícita antes de editar um teste antigo.

## User Directives
1. **[2026-10-09] Sem jargão do Powell em nomes públicos**
   Do instead: parâmetro `max_expanded_actions`; abreviação `maxexp` em chave de pasta e título. Não usar `d_thr`.

2. **[2026-10-09] Comentários/estilo MCTS em português**
   Do instead: manter comentários e docstrings do arquivo MCTS em português ao alterar.
