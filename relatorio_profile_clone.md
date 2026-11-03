# Relatório: clone do ambiente

Medição em 16 out 2026. Os dois perfis rodaram o mesmo script, com o mesmo seed, e tomaram as mesmas 30 ações. A diferença é só o código do clone.

## Resultado

O trabalho medido (`main` do script, tempo de CPU do cProfile) caiu de **81,7 s para 29,5 s** (2,8×, 52 s a menos).

O clone em si (`clone_gym_env`, 1.790 chamadas nos dois lados) caiu de **65,2 s para 14,4 s** (4,5×). Cada clone passou de **36 ms para 8 ms**.

Quase todo o ganho está aí. Fora do clone, o `main` gastou 16,5 s antes e 15,0 s depois. A simulação SimPy em si quase não mudou.

As 30 decisões do MCTS foram idênticas: `8 7 1 6 0 3 0 3 2 9 7 9 2 7 1 2 0 1 8 2 9 1 6 3 4 1 7 5 8 4`.

## Como foi medido

1. `git stash push` dos 7 arquivos alterados (o código do clone voltou ao commit). Arquivos não rastreados em `.cursor/` ficaram de fora.
2. Perfil do commit:

```bash
./venv/bin/python -m cProfile -o output_antigo.prof scripts/script_for_profile_code.py
```

3. `git stash pop`. A árvore de trabalho voltou ao que estava.
4. O mesmo comando, gravando `output_novo.prof`.

O script usa o cenário `complex.json`, seed `101010`, 30 decisões e MCTS com `LowestCostDriverOptimizerGym`, `alpha=0.9`, horizonte 10, 32 iterações, profundidade 4, `max_expanded_actions=3`, `expansion_order=heuristic`. O otimizador coloca o ambiente em `EVALUATING` antes da busca, e cada expansão clona com `future="resample"`.

O cProfile deixa o processo mais lento do que uma execução normal. Os dois lados foram medidos do mesmo jeito, então a comparação vale. O tempo de parede do processo (import do TensorFlow incluído) foi 95,8 s contra 43,6 s.

O print de cada decisão inclui `assign_driver_to_order` e o `step`, arredondado a 0,1 s. A primeira decisão foi de 1,9 s para 0,8 s. A última, de 3,8 s para 1,1 s. No código antigo o tempo sobe junto com o episódio. No novo, fica quase plano.

## O que o diff faz

O custo antigo era `copy.deepcopy` no grafo do ambiente, mais duas caminhadas completas: uma para arrancar ponteiros SimPy antes da cópia, outra para religá-los no clone. O deepcopy também consumia o RNG do ambiente original, que precisava ser restaurado. Tudo isso em cima de um log de eventos que só cresce.

O código novo troca isso por cinco cortes:

1. **`_copy_graph` no lugar do deepcopy.** Despacho por tipo para lista, dict, tupla, deque, set e objetos do domínio. Enum, função e escalar NumPy são compartilhados. O ponteiro SimPy vira `None` na hora da cópia e o slot é anotado para receber o ambiente novo. O original não é mais mutilado e restaurado.
2. **Log de eventos fora da cópia.** `copy_events=False` por padrão. A lista é retirada antes da cópia e devolvida ao ambiente real. O clone começa com lista vazia.
3. **RNG só quando `future="copy"`.** No `resample` (o caminho do MCTS e do rollout) o estado do gerador é descartado e o clone é ressemeado. Some o snapshot, o deepcopy da seed sequence e a restauração do RNG original.
4. **`EnvMode.HYPOTHETICAL`.** Clone de `resample` não herda `EVALUATING`. `collects_episode_statistics()` só é verdade em `TESTING` e `EVALUATING`, então o passo hipotético não atualiza estatística de episódio. O mesmo portão vale para o impacto de reordenação de rota no motorista.
5. **O `experiments/example.yaml` só acrescenta variantes de MCTS.** Não entra neste script.

## Onde o tempo foi

Tempo cumulativo, 1.790 clones em cada perfil:

| Função | Antigo | Novo |
| --- | ---: | ---: |
| `clone_gym_env` | 65,20 s | 14,42 s |
| `copy.deepcopy` | 35,39 s em 20.871.239 chamadas | 0,03 s em 12.861 chamadas |
| `_strip_simpy_refs` | 10,18 s | não existe |
| `_bind_new_env` | 10,00 s | não existe |
| `_copy_graph` | não existe | 7,64 s em 5.399.219 chamadas |
| `update_statistics_variables` | 2,28 s em 767.172 chamadas | 0,01 s em 1.995 chamadas |
| tempo exclusivo em `copy.py` | 25,21 s | 0,02 s |
| tempo exclusivo em `env_clone.py` | 19,21 s | 8,36 s |

A maquinaria de cópia (deepcopy mais as duas caminhadas) era cerca de 55 s. O `_copy_graph` faz o mesmo papel em 7,6 s.

O que sobrou dentro dos 14,4 s do clone é a cópia do domínio (7,6 s) e o retrato dos processos SimPy (`capture_wakes`, 2,4 s). Esse retrato custava o mesmo antes. Ele só aparece agora porque o deepcopy deixou de escondê-lo.

`update_statistics_variables` explica pouco do relógio (cerca de 2 s), mas o volume muda de verdade: o ambiente real fica `EVALUATING` durante a busca, e o clone antigo herdava esse modo. Cada passo hipotético atualizava estatística. O modo `HYPOTHETICAL` tira isso do rollout.

## Leitura

Para esta carga, o clone era 80% do `main`. Passou a ser 49%. A busca faz o mesmo número de clones e escolhe os mesmos motoristas, em 2,8× menos tempo de CPU.

O próximo teto, se ainda doer, é o que restou no clone: copiar o domínio e recriar os generators SimPy. Não é o deepcopy.
