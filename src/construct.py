"""Pesquisa informada por inserção: cada nível da árvore coloca um pedido nas rotas."""
import heapq
import itertools
import math
from time import time as now

from informed import SearchResult
from local_search import _insertions


def _best_insertions(p, routes, costs, item, k):
    """As k inserções viáveis do pedido que acrescentam menos km."""
    found = []
    for vid, route in routes.items():
        for cand in _insertions(route, item):
            cost = p.cost_function(cand, p.veh_by_id[vid])
            if cost < math.inf:
                found.append((cost - costs[vid], len(found), vid, cand, cost))
    return heapq.nsmallest(k, found)


def _estimates(p, order, heuristic):
    """h por profundidade: km estimados para os pedidos que ainda faltam."""
    d = p.depot
    trips = [p.travel(r.pickup_loc, d)[0] + p.travel(d, r.delivery_loc)[0]
             for r in (p.req_by_id[i] for i in order)]
    combine = sum if heuristic == "informative" else lambda x: max(x, default=0.0)
    return [combine(trips[n:]) for n in range(len(order) + 1)]


def _search(p, order, algorithm, heuristic, w, budget, branching):
    """Best-first com uma ordem fixa. Devolve (rotas ou None, expansões, pedido que bloqueou)."""
    h, tie = _estimates(p, order, heuristic), itertools.count()
    routes = {v.vehicle_id: [] for v in p.vehicles}
    costs = {v.vehicle_id: 0.0 for v in p.vehicles}
    frontier = [(0.0, 0, 0.0, next(tie), routes, costs)]
    expanded, deepest = 0, 0
    while frontier and expanded < budget:
        _, depth, g, _, routes, costs = heapq.heappop(frontier)
        depth = -depth
        if depth == len(order):
            return routes, expanded, None
        expanded += 1
        deepest = max(deepest, depth)
        children = _best_insertions(p, routes, costs, order[depth], branching)
        if not children:
            return None, expanded, order[depth]
        for extra, _, vid, cand, cost in children:
            f = h[depth + 1] + (0.0 if algorithm == "greedy" else (g + extra) / w)
            heapq.heappush(frontier, (f, -(depth + 1), g + extra, next(tie),
                                      {**routes, vid: cand}, {**costs, vid: cost}))
    return None, expanded, order[min(deepest, len(order) - 1)]


def informed_search(p, algorithm="astar", heuristic="admissible", w=1.0,
                    max_expansions=40_000, branching=3):
    """Greedy (f = h) ou A* (f = g + w*h). Se um pedido bloqueia, passa para a frente."""
    start, total = now(), 0
    order = [r.item_id for r in sorted(p.requests, key=lambda r: r.delivery_window[1])]
    seen = set()
    while total < max_expansions and tuple(order) not in seen:
        seen.add(tuple(order))
        routes, expanded, blocked = _search(p, order, algorithm, heuristic, w,
                                            min(max_expansions - total, 600), branching)
        total += expanded
        if routes is not None:
            return SearchResult(routes, p.solution_cost(routes), total, now() - start, "solved")
        order.remove(blocked)
        order.insert(0, blocked)
    return SearchResult({}, math.inf, total, now() - start, "limit")