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
1. **[2026-10-16] Clone: nunca compartilhar Map/RNG**
   Do instead: casca nova de `GridMap` (`_copy_map`); compartilhar só folhas imutáveis + config (`_IMMUTABLE_CONFIG_ATTRS`, `Catalog`). `rng` e `generated_points` sempre por ambiente. Reseed com `next_n`/`spawn(n)` (≡ `spawn(1)×n`); não trocar BitGenerator sem aceitar quebra de replicabilidade. `FoodDeliverySimpyEnv.step`: early-return se `env_mode is HYPOTHETICAL`.

2. **[2026-10-16] Resume de avaliação: seed por índice**
   Do instead: sempre `derive_episode_seeds(seed, num_runs)[i]` para o episódio `i`; checkpoint só confia na interseção csv∩npz com seed igual; `savez` atômico com sufixo `.writing.npz` (numpy acrescenta `.npz` se faltar).

3. **[2026-10-09] MCTS: ordem de expansão em `_order_untried_actions`**
   Do instead: `expansion_order=immediate` (C(S,x)+`pending`) ou `heuristic` (`ranked_actions` da base, expand sob demanda). Trocar proxy só nesse método.

4. **[2026-10-09] Novo hiperparâmetro MCTS: fio completo (catálogo/scripts/docs)**
   Do instead: espelhar `max_expanded_actions` / `expansion_order` — `MCTSVariantSpec`, `parse_mcts_cli`, `mcts_result_key` (sufixos `_maxexpK` / `_ordheur` só quando não-default), builder, extras, experiment YAML, helps e docs.

5. **[2026-10-09] `ranked_actions` só em bases com critério**
   Do instead: implementar em `nearest`/`lowest`/`random`; `first` não tem; `expansion_order=heuristic` + `first` deve falhar na CLI e no construtor.

6. **[2026-10-09] Proibido alterar testes existentes**
   Do instead: corrigir produção; testes novos são ok; pedir aprovação explícita antes de editar um teste antigo.

## User Directives
1. **[2026-10-09] Sem jargão do Powell em nomes públicos**
   Do instead: parâmetro `max_expanded_actions`; abreviação `maxexp` em chave de pasta e título. Não usar `d_thr`.

2. **[2026-10-09] Comentários/estilo MCTS em português**
   Do instead: manter comentários e docstrings do arquivo MCTS em português ao alterar.
