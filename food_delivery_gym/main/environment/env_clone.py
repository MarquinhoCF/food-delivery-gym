"""
Clone determinístico de um ambiente FoodDelivery SimPy/Gym em tempo real.

Processos SimPy são suportados por geradores Python, que não podem ser copiados profundamente.
Este módulo captura as esperas pendentes da fila SimPy, copia o estado do domínio e reinicia processos equivalentes a partir de pontos de resumo nomeados.
"""

from __future__ import annotations

import copy
import enum
import pickle
import types
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Optional

import numpy as np
from simpy.core import Environment as SimpyEnvironment
from simpy.events import Initialize, Process, Timeout

from food_delivery_gym.main.actors.resume import ResumeCursor
from food_delivery_gym.main.environment.env_mode import EnvMode
from food_delivery_gym.main.environment.food_delivery_simpy_env import FoodDeliverySimpyEnv
from food_delivery_gym.main.generator.initial_generator import InitialGenerator
from food_delivery_gym.main.generator.poisson_order_generator import PoissonOrderGenerator
from food_delivery_gym.main.utils.rng_factory import RngFactory


# Quais argumentos de domínio / extras cada processo auto-resumível precisa na clonagem.
# Nomes faltantes levantam em _make_resume_generator para que novos processos não sejam esquecidos.
PROCESS_RESUME_SPEC: dict[str, dict[str, Any]] = {
    "process_order_requests": {},
    "process_order_request": {"args": ("order",), "phase": "accept_wait"},
    "process_accepted_orders": {"extras_keys": ("cook_index",)},
    "prepare_order": {
        "args": ("cook", "order"),
        "use_phase": True,
        "extras_keys": ("remaining_prep", "excess_alloc"),
    },
    "process_route_requests": {},
    "sequential_processor": {"args": ("route_segment",)},
    "picking_up": {"args": ("order",), "use_phase": True},
    "delivering": {"args": ("order",)},
    "move_to": {"args": ("destination",)},
    "wait_customer_pick_up_order": {"args": ("order",)},
    "receive_order": {"args": ("order", "driver"), "phase": "receive"},
    "generate": {"pass_env": True, "extras_keys": ("arrival_index",)},
}

ENV_REF_ATTRS = ("_environment", "environment")
_ENV_SLOTS = "env_slots"


@dataclass
class WakeSpec:
    eid: int
    time: float
    priority: int
    remaining: float
    co_name: str
    owner_id: int
    chain_names: list[str]
    object_ids: dict[str, int] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)


def _callback_owner_process(event) -> Optional[Process]:
    for callback in event.callbacks or []:
        owner = getattr(callback, "__self__", None)
        if isinstance(owner, Process):
            return owner
    return None


def _process_chain(event) -> list[Process]:
    chain: list[Process] = []
    current = event
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        process = _callback_owner_process(current)
        if process is None:
            break
        chain.append(process)
        current = process
    return chain


def _innermost_generator(process: Process, *, skip_private: bool = True):
    generator = process._generator
    seen: set[int] = set()
    while generator is not None and id(generator) not in seen:
        seen.add(id(generator))
        inner = getattr(generator, "gi_yieldfrom", None)
        if inner is None:
            break
        inner_name = inner.gi_code.co_name if getattr(inner, "gi_code", None) else ""
        if skip_private and inner_name.startswith("_"):
            break
        generator = inner
    return generator


def _generator_name(process: Process) -> str:
    generator = _innermost_generator(process)
    if generator is None:
        return "<none>"
    return generator.gi_code.co_name


def _generator_self(process: Process):
    generator = _innermost_generator(process)
    if generator is None or generator.gi_frame is None:
        return None
    return generator.gi_frame.f_locals.get("self")


def _generator_locals(process: Process) -> dict:
    generator = _innermost_generator(process)
    if generator is None or generator.gi_frame is None:
        return {}
    return dict(generator.gi_frame.f_locals)


def _canonical_process_name(name: str) -> str:
    if name.startswith("resume_"):
        return name[len("resume_"):]
    return name


def _plain_extra(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _prepare_order_phase(process: Process) -> tuple[str, dict]:
    generator = process._generator
    loc = _generator_locals(process)
    inner = getattr(generator, "gi_yieldfrom", None)
    if inner is not None and getattr(inner, "gi_code", None) is not None:
        if inner.gi_code.co_name == "_handle_driver_allocation":
            if "remaining_time_to_prepare" in loc:
                return "alloc_wait", {"remaining_prep": loc["remaining_time_to_prepare"]}
            return "excess_alloc", {}
    if "remaining_time_to_prepare" in loc:
        return "remaining_prep", {}
    extras = {}
    if "time_to_allocate_driver" in loc and "time_to_prepare" in loc:
        extras["excess_alloc"] = loc["time_to_allocate_driver"] - loc["time_to_prepare"]
    return "prep_before_excess", extras

"""
Como generators Python não podem ser copiados, precisamos capturar o estado de cada processo SimPy e reconstituí-los no clone. 
O SimPy mantém uma fila de eventos futuros em env._queue: tuplas (time, priority, eid, event). Cada event pendente (tipicamente 
um Timeout) está associado, através de callbacks, a um Process que está "dormindo" esperando aquele tempo passar.
A função `capture_wakes` varre essa fila e, para cada processo dormindo, produz um WakeSpec, um retrato do que é preciso para 
recriá-lo depois.
"""
def capture_wakes(env: FoodDeliverySimpyEnv) -> list[WakeSpec]:
    wakes: list[WakeSpec] = []
    seen_outer: set[int] = set()

    for time, priority, eid, event in list(env._queue):
        if isinstance(event, Initialize):
            continue # Ignora eventos de inicialização (não representam um processo "esperando algo").

        # Sobe a cadeia de callbacks (event -> processo dono -> evento que ele espera -> processo dono desse...) 
        # até achar o processo mais "externo" (o que efetivamente está em espera de tempo, tipo um 
        # yield env.timeout(...)). Isso evita capturar o mesmo processo mais de uma vez quando vários eventos 
        # internos apontam pro mesmo processo raiz.
        chain = _process_chain(event)
        if not chain:
            continue
        outermost = chain[-1]
        if id(outermost) in seen_outer:
            continue
        seen_outer.add(id(outermost))

        owner = _generator_self(outermost) # Dono do método generator (O objeto self, ex.: uma instância de Driver, Cook, PoissonOrderGenerator...)
        raw_name = _generator_name(outermost) # Nome do método generator (ex.: "prepare_order", "picking_up", "generate", etc)
        co_name = _canonical_process_name(raw_name) # Nome do método normalizado (removendo o prefixo "resume_" se o processo já era, ele mesmo, resultado de um resume anterior).
        if owner is None:
            raise RuntimeError(f"Processo SimPy sem 'self': {raw_name}")

        # Geradores "iniciais" que só rodam uma vez (não recorrentes) são descartados 
        # Apenas o PoissonOrderGenerator precisa ser recapturado pois é recorrente
        if co_name == "generate" and isinstance(owner, InitialGenerator) and not isinstance(owner, PoissonOrderGenerator):
            continue

        # Calcula quanto tempo ainda falta para o evento disparar, em vez de guardar o tempo absoluto
        remaining = max(0.0, float(time) - float(env.now))
        object_ids: dict[str, int] = {}
        extras: dict[str, Any] = {}
        loc = _generator_locals(outermost)
        innermost_name = _canonical_process_name(_generator_name(chain[0]))

        # Usando _generator_locals (que lê gi_frame.f_locals do generator), ele pega as variáveis locais do processo 
        # pausado e guarda o id() dos objetos de domínio referenciados (não os objetos em si). Isso é essencial 
        # porque, depois do deepcopy, esses objetos originais viram cópias novas, o id() original serve de chave num 
        # dicionário memo (id(original) -> cópia) para remapear a referência certa depois.
        for key in ("order", "cook", "route_segment", "driver"):
            if key in loc and loc[key] is not None:
                object_ids[key] = id(loc[key])

        # Destination é tratado à parte: se for uma tupla de coordenadas (imutável, sem identidade problemática) é guardada 
        # direto como valor; senão guardada por id() também.
        if "destination" in loc and loc["destination"] is not None:
            dest = loc["destination"]
            if isinstance(dest, tuple):
                extras["destination"] = dest
            else:
                object_ids["destination"] = id(dest)

        # Capturando o "esatado fino" de cada processo:
        # Cada tipo de processo (co_name) precisa de informação extra específica para saber exatamente em que ponto retomar, 
        # porque um mesmo método pode ter múltiplos pontos de espera:

        if co_name == "prepare_order":
            if loc.get("phase") in {"alloc_wait", "remaining_prep", "prep_before_excess", "excess_alloc"}:
                phase = loc["phase"]
                extras["phase"] = phase
                if phase == "alloc_wait" and loc.get("remaining_prep") is not None:
                    extras["remaining_prep"] = loc["remaining_prep"]
                if phase in {"prep_before_excess", "excess_alloc"} and loc.get("excess_alloc") is not None:
                    extras["excess_alloc"] = loc["excess_alloc"]
            else:
                phase, phase_extras = _prepare_order_phase(outermost)
                extras["phase"] = phase
                extras.update(phase_extras)

        elif co_name == "picking_up":
            extras["phase"] = loc.get("phase") or ("moving" if innermost_name == "move_to" else "waiting_ready")

        elif co_name == "process_accepted_orders":
            cook = loc.get("cook")
            if cook in getattr(owner, "cooks", []):
                extras["cook_index"] = owner.cooks.index(cook)
            elif "cook_index" in loc:
                extras["cook_index"] = int(loc["cook_index"])
            else:
                extras["cook_index"] = 0

        elif co_name == "generate" and isinstance(owner, PoissonOrderGenerator):
            extras["arrival_index"] = owner.current_order_id - 1

        elif co_name == "sequential_processor":
            segment = getattr(owner, "current_route_segment", None) or loc.get("route_segment")
            if segment is not None:
                object_ids["route_segment"] = id(segment)

        extras = {key: _plain_extra(value) for key, value in extras.items()}

        # Guarda tudo: quando o evento aconteceria, prioridade (para desempate determinístico no SimPy), quanto 
        # tempo falta, qual método/processo é, quem é o dono (por id, para remapear depois), a cadeia de nomes dos 
        # processos aninhados, e os object_ids/extras específicos da fase.
        wakes.append(WakeSpec(
            eid=int(eid),
            time=float(time),
            priority=int(priority),
            remaining=remaining,
            co_name=co_name,
            owner_id=id(owner),
            chain_names=[_canonical_process_name(_generator_name(p)) for p in chain],
            object_ids=object_ids,
            extras=extras,
        ))

    # Ordena para reconstrução determinística, replicando a ordem de desempate que o próprio SimPy usaria.
    wakes.sort(key=lambda spec: (spec.time, spec.priority, spec.eid))
    return wakes


def _mapped(memo: dict, object_id: Optional[int], label: str):
    if object_id is None:
        return None
    if object_id not in memo:
        raise RuntimeError(f"Clone: objeto '{label}' (id={object_id}) não foi copiado")
    return memo[object_id]


def _make_resume_generator(spec: WakeSpec, owner, memo: dict, new_env: FoodDeliverySimpyEnv):
    name = spec.co_name
    if name not in PROCESS_RESUME_SPEC:
        raise RuntimeError(
            f"Processo SimPy sem registro de resume: {name} (cadeia={spec.chain_names}, "
            f"tipo={type(owner).__name__}). Adicione-o a PROCESS_RESUME_SPEC e torne o "
            f"método auto-resumível com ResumeCursor."
        )

    cfg = PROCESS_RESUME_SPEC[name]
    extras = spec.extras
    object_ids = spec.object_ids

    order = _mapped(memo, object_ids.get("order"), "order")
    cook = _mapped(memo, object_ids.get("cook"), "cook")
    route_segment = _mapped(memo, object_ids.get("route_segment"), "route_segment")
    driver = _mapped(memo, object_ids.get("driver"), "driver")
    destination = extras.get("destination") or _mapped(memo, object_ids.get("destination"), "destination")

    if name == "picking_up" and order is None and getattr(owner, "current_route_segment", None) is not None:
        order = owner.current_route_segment.order
    if name in ("delivering", "wait_customer_pick_up_order") and order is None:
        if getattr(owner, "current_route_segment", None) is not None:
            order = owner.current_route_segment.order
    if name == "sequential_processor" and route_segment is None:
        route_segment = getattr(owner, "current_route_segment", None)
    if name == "move_to" and destination is None and getattr(owner, "current_route_segment", None) is not None:
        destination = owner.current_route_segment.coordinate

    arg_values = {
        "order": order,
        "cook": cook,
        "route_segment": route_segment,
        "driver": driver,
        "destination": destination,
    }

    kwargs: dict[str, Any] = {}
    for arg_name in cfg.get("args", ()):
        kwargs[arg_name] = arg_values[arg_name]

    if cfg.get("pass_env"):
        kwargs["env"] = new_env

    cursor_extras = {key: extras[key] for key in cfg.get("extras_keys", ()) if key in extras}
    phase = extras.get("phase") if cfg.get("use_phase") else cfg.get("phase")
    kwargs["resume"] = ResumeCursor(
        phase=phase,
        remaining=spec.remaining,
        extras=cursor_extras,
    )

    method = getattr(owner, name, None)
    if method is None:
        raise RuntimeError(
            f"Owner {type(owner).__name__} não possui método '{name}' para resume"
        )
    return method(**kwargs)


def _clone_numpy_rng(state_blob: bytes) -> np.random.Generator:
    bit_generator = np.random.PCG64()
    bit_generator.state = pickle.loads(state_blob)
    return np.random.Generator(bit_generator)


def _collect_rng_owners(src: FoodDeliverySimpyEnv):
    owners = [src.map, *src.generators, *src.state.customers, *src.state.establishments, *src.state.drivers]
    return [owner for owner in owners if owner is not None and getattr(owner, "rng", None) is not None]


def _snapshot_rng_states(src: FoodDeliverySimpyEnv) -> dict[int, bytes]:
    return {id(owner): pickle.dumps(owner.rng.bit_generator.state) for owner in _collect_rng_owners(src)}


def _apply_rng_states(owners_and_clones, states: dict[int, dict]) -> None:
    for source_id, cloned in owners_and_clones:
        if source_id not in states:
            continue
        cloned.rng = _clone_numpy_rng(states[source_id])


def _reseed_clone_rngs(env: FoodDeliverySimpyEnv, scenario_seed: int) -> None:
    """Troca a fábrica e os RNGs do clone por um cenário independente do ambiente real."""
    factory = RngFactory(seed=scenario_seed)
    env.rng_factory = factory
    owners = _collect_rng_owners(env)
    # spawn(n) ≡ spawn(1)×n na mesma ordem; um spawn só evita overhead no reseed do MCTS.
    for owner, rng in zip(owners, factory.next_n(len(owners))):
        owner.rng = rng


def _resample_unrealized_demand(env: FoodDeliverySimpyEnv) -> dict[int, float | None]:
    """
    Reamostra chegadas ainda não criadas.

    Retorna, por id do gerador clonado, a espera até a primeira chegada nova
    (None se o cenário não tiver mais pedidos).
    """
    waits: dict[int, float | None] = {}
    for generator in env.generators:
        if isinstance(generator, PoissonOrderGenerator):
            waits[id(generator)] = generator.replace_unrealized_arrivals(env.now)
    return waits


_MEMO_MISS = object()
_RNG_PENDING = object()

# Listas/tuplas de configuração criadas no setup e só lidas depois.
# Compartilhar a identidade evita copiar o container; RNG nunca entra aqui.
_IMMUTABLE_CONFIG_ATTRS = frozenset({
    "prepare_time",
    "operating_radius",
    "production_capacity",
    "items",
})

# Folhas imutáveis: devolve o mesmo objeto sem gravar no memo (ints pequenos
# poluiriam o memo e o id() nem é estável entre processos de domínio).
_LEAF_TYPES: set[type] = {
    type(None), bool, int, float, str, bytes, complex, range, slice,
}
_pending = [np.generic]
while _pending:
    _scalar = _pending.pop()
    _pending.extend(_scalar.__subclasses__())
    if _scalar is not np.generic:
        _LEAF_TYPES.add(_scalar)
del _pending, _scalar


def _share(obj: Any, memo: dict) -> Any:
    memo[id(obj)] = obj
    return obj


def _copy_leaf(obj: Any, memo: dict) -> Any:
    return obj


def _copy_list(obj: list, memo: dict) -> list:
    copied: list = []
    memo[id(obj)] = copied
    for item in obj:
        copied.append(_copy_graph(item, memo))
    return copied


def _copy_dict(obj: dict, memo: dict) -> dict:
    copied: dict = {}
    memo[id(obj)] = copied
    for key, value in obj.items():
        copied[_copy_graph(key, memo)] = _copy_graph(value, memo)
    return copied


def _copy_tuple(obj: tuple, memo: dict) -> tuple:
    items = [_copy_graph(item, memo) for item in obj]
    cached = memo.get(id(obj), _MEMO_MISS)
    if cached is not _MEMO_MISS:
        return cached
    for old, new in zip(obj, items):
        if old is not new:
            return tuple(items)
    return obj


def _copy_deque(obj: deque, memo: dict) -> deque:
    copied = deque(maxlen=obj.maxlen)
    memo[id(obj)] = copied
    for item in obj:
        copied.append(_copy_graph(item, memo))
    return copied


def _copy_set(obj: set, memo: dict) -> set:
    copied: set = set()
    memo[id(obj)] = copied
    for item in obj:
        copied.add(_copy_graph(item, memo))
    return copied


def _copy_frozenset(obj: frozenset, memo: dict) -> frozenset:
    copied = frozenset(_copy_graph(item, memo) for item in obj)
    memo[id(obj)] = copied
    return copied


def _copy_ndarray(obj: np.ndarray, memo: dict) -> np.ndarray:
    if obj.dtype == object:
        copied = np.empty_like(obj)
        memo[id(obj)] = copied
        for index in np.ndindex(obj.shape):
            copied[index] = _copy_graph(obj[index], memo)
        return copied
    copied = obj.copy()
    memo[id(obj)] = copied
    return copied


def _defer_rng(obj: Any, memo: dict) -> Any:
    """Não copia o Generator: resample troca por um fluxo novo e copy instala a foto."""
    cached = memo.get(id(obj), _MEMO_MISS)
    if cached is not _MEMO_MISS:
        return cached
    memo[id(obj)] = _RNG_PENDING
    return _RNG_PENDING


def _copy_numpy(obj: Any, memo: dict) -> Any:
    if isinstance(obj, np.ndarray):
        return _copy_ndarray(obj, memo)
    if isinstance(obj, (np.random.Generator, np.random.BitGenerator, np.random.SeedSequence)):
        return _defer_rng(obj, memo)
    return _copy_leaf(obj, memo)


def _copy_map(obj: Any, memo: dict) -> Any:
    """
    Casca nova do mapa: size (int) é imutável e compartilhado; generated_points
    e rng são sempre próprios do clone. Nunca compartilha a identidade do Map.
    """
    copied = type(obj).__new__(type(obj))
    memo[id(obj)] = copied
    copied.size = obj.size
    src_points = obj.generated_points
    copied.generated_points = dict(src_points)
    memo[id(src_points)] = copied.generated_points
    rng = getattr(obj, "rng", None)
    copied.rng = _defer_rng(rng, memo) if rng is not None else None
    return copied


def _copy_domain(obj: Any, memo: dict) -> Any:
    if isinstance(obj, enum.Enum):
        return obj
    copied = type(obj).__new__(type(obj))
    memo[id(obj)] = copied
    dst = copied.__dict__
    slots = memo.get(_ENV_SLOTS)
    for key, value in obj.__dict__.items():
        if key in ENV_REF_ATTRS and isinstance(value, SimpyEnvironment):
            dst[key] = None
            if slots is not None:
                slots.append((copied, key))
            continue
        if key == "rng":
            dst[key] = _defer_rng(value, memo) if value is not None else None
            continue
        value_type = type(value)
        if value_type in _LEAF_TYPES or isinstance(value, enum.Enum):
            dst[key] = value
            continue
        if key in _IMMUTABLE_CONFIG_ATTRS:
            dst[key] = _share(value, memo)
            continue
        dst[key] = _copy_graph(value, memo)
    return copied


def _copy_other(obj: Any, memo: dict) -> Any:
    if isinstance(obj, types.MethodType):
        copied = types.MethodType(obj.__func__, _copy_graph(obj.__self__, memo))
        memo[id(obj)] = copied
        return copied
    cls = type(obj)
    module = cls.__module__
    if module == "numpy" or module.startswith("numpy."):
        return _copy_numpy(obj, memo)
    if module.startswith("food_delivery_gym.") and hasattr(obj, "__dict__"):
        # Aquecimento do despacho: a 1ª vez classifica, as próximas vão ao dict.
        if cls.__name__ == "GridMap" or module.endswith(".grid_map"):
            _COPY_DISPATCH[cls] = _copy_map
            return _copy_map(obj, memo)
        if cls.__name__ == "Catalog" and module.endswith("establishment.catalog"):
            # Catálogo + items só são lidos após o setup.
            _COPY_DISPATCH[cls] = _share
            return _share(obj, memo)
        _COPY_DISPATCH[cls] = _copy_domain
        return _copy_domain(obj, memo)
    return copy.deepcopy(obj, memo)


_COPY_DISPATCH: dict[type, Any] = {
    list: _copy_list,
    dict: _copy_dict,
    tuple: _copy_tuple,
    deque: _copy_deque,
    set: _copy_set,
    frozenset: _copy_frozenset,
    types.FunctionType: _share,
    types.BuiltinFunctionType: _share,
    types.BuiltinMethodType: _share,
}
for _atomic in _LEAF_TYPES:
    _COPY_DISPATCH[_atomic] = _copy_leaf


def _copy_graph(obj: Any, memo: dict) -> Any:
    """
    Cópia do bundle com o mesmo contrato do deepcopy.

    Um id original aponta para um único objeto novo (ciclos inclusive).
    Folha imutável (escalar, enum, str) e config congelada (_IMMUTABLE_CONFIG_ATTRS,
    Catalog) são o mesmo objeto. Map e todo dono de RNG ganham casca nova; o
    Generator fica sentinela. Ponteiro de SimPy em atributo de domínio vira None
    e é anotado para o ambiente novo.
    """
    if isinstance(obj, SimpyEnvironment):
        return None
    obj_type = type(obj)
    if obj_type in _LEAF_TYPES:
        return obj
    if isinstance(obj, enum.Enum):
        return obj
    cached = memo.get(id(obj), _MEMO_MISS)
    if cached is not _MEMO_MISS:
        return cached
    copier = _COPY_DISPATCH.get(obj_type)
    if copier is not None:
        return copier(obj, memo)
    return _copy_other(obj, memo)


def clone_simpy_env(
    src: FoodDeliverySimpyEnv,
    *,
    future: Literal["copy", "resample"] = "copy",
    scenario_seed: int | None = None,
    copy_events: bool = False,
) -> tuple[dict, FoodDeliverySimpyEnv]:
    if future not in ("copy", "resample"):
        raise ValueError("future deve ser 'copy' ou 'resample'")
    if future == "resample" and scenario_seed is None:
        raise ValueError("clone(future='resample') requer scenario_seed")

    # Captura um "retrato" de todos os processos SimPy pendentes (quem são, em que fase, quanto tempo falta)
    wakes = capture_wakes(src)

    # copy precisa da foto para o replay. resample joga o estado fora e ressemeia.
    resample = future == "resample"
    rng_states = None if resample else _snapshot_rng_states(src)
    factory_seq = None
    if not resample and src.rng_factory is not None:
        factory_seq = copy.deepcopy(src.rng_factory._seed_sequence)

    # Agrupa em um dict só as partes do estado do ambiente que precisam ser deep-copiadas
    bundle = {
        "map": src.map,
        "generators": src.generators,
        "state": src._state,
        "core_events": src.core_events,
    }
    # Fora do grafo antes do strip e da cópia: o log só alimenta métrica.
    # O clone começa com lista vazia; o ambiente real recupera a lista original.
    saved_events = None
    if not copy_events:
        saved_events = src._state.events
        src._state.events = []

    # Slots de _environment/environment anotados durante a cópia. O original não é mexido.
    env_slots: list[tuple[Any, str]] = []
    memo: dict = {_ENV_SLOTS: env_slots}
    try:
        copied = _copy_graph(bundle, memo)
    finally:
        if saved_events is not None:
            src._state.events = saved_events

    # Cria um novo ambiente SimPy "vazio" (initialize=False evita já disparar a lógica normal de inicialização/agendamento, 
    # pois vamos montar o estado manualmente a partir do clone).
    rng_factory = RngFactory(seed_sequence=factory_seq) if factory_seq is not None else None
    new_env = FoodDeliverySimpyEnv(
        map=copied["map"],
        generators=copied["generators"],
        optimizer=None,
        view=None,
        rng_factory=rng_factory,
        initialize=False,
    )
    new_env._now = src.now
    new_env._state = copied["state"]
    new_env.core_events = copied["core_events"]
    # resample é busca (rollout/MCTS): não herda EVALUATING e não mede estatística.
    new_env.env_mode = EnvMode.HYPOTHETICAL if resample else src.env_mode
    new_env.last_time_step = src.last_time_step

    for obj, key in env_slots:
        obj.__dict__[key] = new_env

    # copy: mesmos bit-generators do instante da captura (replay determinístico).
    # resample: cenário hipotético, independente do fluxo que o ambiente real ainda vai consumir.
    resampled_waits: dict[int, float | None] = {}
    if future == "resample":
        _reseed_clone_rngs(new_env, int(scenario_seed))
        resampled_waits = _resample_unrealized_demand(new_env)
    else:
        _apply_rng_states(
            ((id(owner), memo[id(owner)]) for owner in _collect_rng_owners(src) if id(owner) in memo),
            rng_states,
        )

    # Para cada processo capturado em `wakes`, recria um generator equivalente a partir do ponto de execução salvo (fase, tempo 
    # restante, objetos referenciados) e o agenda no novo ambiente.
    scheduled_generate: set[int] = set()
    for spec in wakes:
        owner = _mapped(memo, spec.owner_id, spec.co_name)
        if future == "resample" and spec.co_name == "generate" and isinstance(owner, PoissonOrderGenerator):
            wait = resampled_waits.get(id(owner))
            if wait is None:
                continue
            spec = replace(spec, remaining=wait)
            scheduled_generate.add(id(owner))
        resume_gen = _make_resume_generator(spec, owner, memo, new_env)
        new_env.process(resume_gen)

    if future == "resample":
        for generator in new_env.generators:
            if not isinstance(generator, PoissonOrderGenerator) or id(generator) in scheduled_generate:
                continue
            if resampled_waits.get(id(generator)) is None:
                continue
            new_env.process(generator.generate(
                new_env,
                resume=ResumeCursor(extras={"arrival_index": generator.current_order_id - 1}),
            ))

    # `env.process()` só agenda um evento `Initialize` urgente para cada processo; aqui esses eventos são "descarregados" sem avançar 
    # o relógio da simulação, fazendo os processos recém-criados chegarem até o mesmo ponto de espera (ex.: aguardando um timeout) 
    # que os processos originais estavam.
    _flush_initialize_events(new_env)
    return memo, new_env


def _flush_initialize_events(env: FoodDeliverySimpyEnv) -> None:
    """
    Inicia processos retomados sem avançar o tempo de simulação.

    `Environment.process` apenas agenda um evento urgente do tipo `Initialize`.
    O processamento desses eventos faz com que o clone aguarde pelos mesmos timeouts
    que a origem; assim, um clone de um clone pode reproduzir esperas equivalentes.
    """
    while env._queue:
        time, _priority, _eid, event = env._queue[0]
        if time != env.now or not isinstance(event, Initialize):
            break
        env.step()


def _orders_generated_from_demand(env: FoodDeliverySimpyEnv) -> int | None:
    generators = [generator for generator in env.generators if isinstance(generator, PoissonOrderGenerator)]
    if not generators:
        return None
    return sum(generator.get_number_of_orders_generated() for generator in generators)


def clone_gym_env(
    env,
    *,
    future: Literal["copy", "resample"] = "copy",
    scenario_seed: int | None = None,
    copy_events: bool = False,
):
    from food_delivery_gym.main.environment.food_delivery_gym_env import FoodDeliveryGymEnv

    if env.simpy_env is None:
        raise RuntimeError("clone() requer um ambiente após reset()")

    cloned = FoodDeliveryGymEnv.__new__(FoodDeliveryGymEnv)
    for key, value in env.__dict__.items():
        # Cópia shallow: Cópia rasa do dicionário de atributos. 
        # Cada atributo é copiado por referência, não por valor
        setattr(cloned, key, value)

    # A partir daqui, o clone precisa de um SimPy Environment separado
    # Para não compartilhar a mesma referência
    memo, new_simpy = clone_simpy_env(
        env.simpy_env,
        future=future,
        scenario_seed=scenario_seed,
        copy_events=copy_events,
    )
    cloned.simpy_env = new_simpy
    if future == "resample":
        cloned.env_mode = EnvMode.HYPOTHETICAL
    cloned.last_simpy_env = None
    cloned.render_mode = None
    cloned.order_generator_config = copy.deepcopy(env.order_generator_config)

    if env.current_order is not None:
        cloned.current_order = memo[id(env.current_order)]
    else:
        cloned.current_order = None

    if env._cached_busy_times is not None:
        cloned._cached_busy_times = np.copy(env._cached_busy_times)

    if future == "resample":
        orders_generated = _orders_generated_from_demand(new_simpy)
        if orders_generated is not None:
            cloned.orders_generated = orders_generated

    return cloned
