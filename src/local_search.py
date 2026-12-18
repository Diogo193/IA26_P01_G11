"""Pesquisa local: Hill Climbing (best improvement) com vizinhança relocate."""
import random
from collections import Counter

def _insertions(route, item):
    """Todas as rotas que resultam de inserir P(item) e D(item) (P antes de D)."""
    for i in range(len(route) + 1):
        for j in range(i, len(route) + 1):
            yield route[:i] + [("P", item)] + route[i:j] + [("D", item)] + route[j:]

def hill_climbing(p, routes, max_iter=500):
    routes = {v: list(r) for v, r in routes.items()}
    veh = p.veh_by_id
    assigned = [(kind, item) for route in routes.values() for kind, item in route]
    expected = Counter(r.item_id for r in p.requests)
    expected_events = Counter(
        event for item in expected for event in (("P", item), ("D", item))
    )
    if Counter(assigned) != expected_events:
        raise ValueError(
            "Initial routes must contain exactly one pickup and one delivery "
            "for every request"
        )
    cost = {v: p.cost_function(r, veh[v]) for v, r in routes.items()}
    history = [sum(cost.values())]

    for _ in range(max_iter):
        best_gain, best_move = 1e-9, None
        for r in p.requests:
            i = r.item_id
            src = next(v for v, rt in routes.items()
                       if any(x == i for _, x in rt))
            src_wo = [s for s in routes[src] if s[1] != i]
            src_wo_cost = p.cost_function(src_wo, veh[src])
            for dst in routes:
                base = src_wo if dst == src else routes[dst]
                old = cost[src] + (cost[dst] if dst != src else 0.0)
                for cand in _insertions(base, i):
                    c = p.cost_function(cand, veh[dst])
                    new = c + (src_wo_cost if dst != src else 0.0)
                    if old - new > best_gain:
                        best_gain, best_move = old - new, (src, dst, src_wo, cand,
                                                           src_wo_cost, c)
        if best_move is None:
            break
        src, dst, src_wo, cand, c_src, c_dst = best_move
        if src != dst:
            routes[src], cost[src] = src_wo, c_src
        routes[dst], cost[dst] = cand, c_dst
        history.append(sum(cost.values()))
    return routes, history

def _insert_best(p, routes, item):
    """Insere o pedido na posição viável que acrescenta menos km."""
    best = None
    for vid, route in routes.items():
        vehicle = p.veh_by_id[vid]
        base = p.cost_function(route, vehicle)
        for cand in _insertions(route, item):
            extra = p.cost_function(cand, vehicle) - base
            if extra < float("inf") and (best is None or extra < best[0]):
                best = (extra, vid, cand)
    if best is None:
        return False
    routes[best[1]] = best[2]
    return True


def _insert_all(p, order):
    """Constrói rotas inserindo os pedidos pela ordem dada; devolve também os que falham."""
    routes = {v.vehicle_id: [] for v in p.vehicles}
    missing = [r.item_id for r in order if not _insert_best(p, routes, r.item_id)]
    return routes, missing


def build_initial(p, seed=1, attempts=200):
    """Repete a inserção com ordens ligeiramente diferentes até servir todos os pedidos."""
    rng = random.Random(seed)
    best = None
    for _ in range(attempts):
        jitter = rng.choice([0, 30, 60, 120, 240])
        side = rng.choice(["availability_window", "delivery_window"])
        end = rng.choice([0, 1])
        order = sorted(p.requests, key=lambda r: getattr(r, side)[end] + rng.random() * jitter)
        routes, missing = _insert_all(p, order)
        if best is None or len(missing) < len(best[1]):
            best = routes, missing
        if not missing:
            break
    return best


def hill_climbing_grupos(p, routes, iterations=60, seed=1):
    """Hill Climbing com vizinhança maior: retira 2 a 4 pedidos próximos e volta a
    inseri-los um a um. Só aceita o vizinho se o custo total baixar."""
    rng = random.Random(seed)
    history = [p.solution_cost(routes)]
    ids = list(p.req_by_id)
    for _ in range(iterations):
        a = p.req_by_id[rng.choice(ids)]
        near = sorted(ids, key=lambda i: abs(p.req_by_id[i].delivery_window[1] - a.delivery_window[1])
                      + p.travel(p.req_by_id[i].delivery_loc, a.delivery_loc)[0])
        out = near[:rng.choice([2, 3, 4])]
        rng.shuffle(out)
        new = {v: [s for s in r if s[1] not in out] for v, r in routes.items()}
        if all(_insert_best(p, new, i) for i in out):
            cost = p.solution_cost(new)
            if cost < history[-1] - 1e-6:
                routes = new
                history.append(cost)
    return routes, history
