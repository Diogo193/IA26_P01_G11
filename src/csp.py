"""CSP: atribuição de pedidos a veículos.

Variáveis   X_i  = veículo que serve o pedido i
Domínios    D(X_i) = veículos que conseguem servir o pedido i sozinho
            (janelas de recolha/entrega, capacidade e regra do armazém)
Restrições  unárias : o pedido cabe, sozinho, no veículo (filtra o domínio inicial)
            binárias: se X_i = X_j = v, os dois pedidos têm de ter uma sequência viável em v
                      (usada pelo AC-3)
            globais : o conjunto de pedidos de cada veículo tem de admitir uma sequência de
                      paragens viável (janelas + capacidade + precedência + armazém),
                      verificada por find_sequence (usada no backtracking e no forward checking)
Restrição suave: minimizar km (LCV) e, opcionalmente, equilibrar a carga entre veículos.
"""
import math
from collections import deque
from dataclasses import dataclass, field
from time import time as now

from local_search import _insertions


@dataclass
class CSPResult:
    assignment: dict
    routes: dict
    cost: float
    nodes: int
    backtracks: int
    seconds: float
    status: str
    ac3_pruned: int = 0                      # valores removidos dos domínios pelo AC-3
    domains: dict = field(default_factory=dict)  # domínios iniciais (após AC-3)


class Blocked(Exception):
    """Um pedido ficou sem veículo possível."""
    def __init__(self, item):
        self.item = item


def find_sequence(p, vehicle, ids, cache, rank):
    """Sequência viável para `ids`: insere um pedido de cada vez, pela ordem `rank`."""
    key = (vehicle.vehicle_id, frozenset(ids))
    if key not in cache:
        if not ids:
            cache[key] = []
        else:
            last = max(ids, key=rank)
            route = find_sequence(p, vehicle, [i for i in ids if i != last], cache, rank)
            options = [] if route is None else [
                (p.cost_function(c, vehicle), c) for c in _insertions(route, last)]
            cost, best = min(options, key=lambda o: o[0], default=(math.inf, None))
            cache[key] = best if cost < math.inf else None
    return cache[key]


def solve_csp(p, use_mrv=True, use_forward_checking=True, use_lcv=True,
              use_ac3=True, balance_penalty_km=0.0, max_backtracks=20_000):
    t_start, cache = now(), {}
    stats = {"nodes": 0, "bt": 0, "ac3": 0}

    front = {}   # pedidos que bloquearam antes: passam a ser tratados primeiro

    def rank(i):
        return (front.get(i, 0), p.req_by_id[i].delivery_window[1], i)

    def seq(vid, ids):
        return find_sequence(p, p.veh_by_id[vid], list(ids), cache, rank)

    def km(vid, ids):
        s = seq(vid, ids)
        return None if s is None else p.cost_function(s, p.veh_by_id[vid])

    # restrições unárias -> domínios iniciais
    domains = {r.item_id: [v.vehicle_id for v in p.vehicles if seq(v.vehicle_id, [r.item_id])]
               for r in p.requests}

    def members(assign, vid):
        return [i for i, v in assign.items() if v == vid]

    # restrição binária: X_i = v e X_j = w são compatíveis?
    def compatible(i, v, j, w):
        return v != w or seq(v, [i, j]) is not None

    def ac3(doms):
        """Consistência de arco: remove de D(X_i) os valores sem suporte em D(X_j)."""
        queue = deque((i, j) for i in doms for j in doms if i != j)
        pruned = 0
        while queue:
            i, j = queue.popleft()
            removed = [v for v in doms[i]
                       if not any(compatible(i, v, j, w) for w in doms[j])]
            if removed:
                for v in removed:
                    doms[i].remove(v)
                pruned += len(removed)
                if not doms[i]:
                    return False, pruned
                queue.extend((k, i) for k in doms if k not in (i, j))
        return True, pruned

    def backtrack(assign, doms):
        if len(assign) == len(doms):
            return dict(assign)
        free = [i for i in doms if i not in assign]
        if use_mrv:
            i = min(free, key=lambda x: (len(doms[x]), rank(x)))
        else:
            i = min(free, key=rank)
        values = list(doms[i])
        if use_lcv:
            def extra(v):
                m = members(assign, v)
                a, b = km(v, m + [i]), km(v, m)
                if a is None:
                    return math.inf
                return a - (b or 0) + balance_penalty_km * len(m)
            values.sort(key=extra)
        for v in values:
            stats["nodes"] += 1
            group = members(assign, v) + [i]
            if seq(v, group) is None:
                stats["bt"] += 1
                continue
            assign[i] = v
            new, ok = doms, True
            if use_forward_checking:
                new = {k: list(x) for k, x in doms.items()}
                for u in new:
                    if u not in assign and v in new[u] and seq(v, group + [u]) is None:
                        new[u].remove(v)
                        if not new[u]:
                            ok = False
                            break
            if ok:
                out = backtrack(assign, new)
                if out is not None:
                    return out
            del assign[i]
            stats["bt"] += 1
        raise Blocked(i)

    if any(not d for d in domains.values()):
        return CSPResult({}, {}, math.inf, 0, 0, now() - t_start, "no_solution")

    if use_ac3:
        ok, stats["ac3"] = ac3(domains)
        if not ok:
            return CSPResult({}, {}, math.inf, 0, 0, now() - t_start, "no_solution",
                             stats["ac3"], domains)

    initial = {k: list(v) for k, v in domains.items()}
    sol = None
    while sol is None and stats["bt"] <= max_backtracks:
        try:
            sol = backtrack({}, domains)
        except Blocked as b:
            front[b.item] = -len(front) - 1 if b.item not in front else min(front.values()) - 1
            cache.clear()
    if sol is None:
        status = "limit" if stats["bt"] > max_backtracks else "no_solution"
        return CSPResult({}, {}, math.inf, stats["nodes"], stats["bt"],
                         now() - t_start, status, stats["ac3"], initial)
    routes = {v.vehicle_id: seq(v.vehicle_id, members(sol, v.vehicle_id))
              for v in p.vehicles}
    return CSPResult(sol, routes, p.solution_cost(routes), stats["nodes"],
                     stats["bt"], now() - t_start, "solved", stats["ac3"], initial)