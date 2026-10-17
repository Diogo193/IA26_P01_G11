"""
algoritmos.py — Agente de rotas pickup & delivery com janelas temporais.

Mantém a API principal do projeto:
    Problem, Vehicle, Request, State
    informed_search, hill_climbing, solve_csp
    SearchResult, CSPResult

Convenções:
- tempos em minutos desde t0;
- custo em quilómetros;
- uma ação é ("P", item_id) ou ("D", item_id);
- os veículos partem e regressam ao respetivo centro;
- chegar cedo implica esperar; chegar depois da janela torna a rota inviável.

Nota importante: os tempos de viagem são os de distance_matrix.csv. A velocidade
do veículo só é usada se o projeto decidir construir os tempos a partir das
distâncias; não é aplicada automaticamente para evitar misturar duas fontes.
"""
from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from time import perf_counter
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

Action = Tuple[str, Optional[object]]
Route = List[Tuple[str, object]]
Solution = Dict[object, Route]
EPS = 1e-9


class DataValidationError(ValueError):
    """Os ficheiros de entrada não permitem construir um problema consistente."""


class Vehicle:
    def __init__(self, vehicle_id, capacity_kg, speed_kmh, depot_loc, refrigerated=False):
        self.vehicle_id = vehicle_id
        self.capacity = float(capacity_kg)
        self.speed = float(speed_kmh)
        self.depot_loc = depot_loc
        self.refrigerated = bool(refrigerated)
        if not math.isfinite(self.capacity) or self.capacity < 0:
            raise DataValidationError(f"Capacidade inválida no veículo {vehicle_id!r}.")
        if not math.isfinite(self.speed) or self.speed <= 0:
            raise DataValidationError(f"Velocidade inválida no veículo {vehicle_id!r}.")


class Request:
    def __init__(self, item_id, order_id, product_id, weight, pickup_loc, delivery_loc,
                 availability_start, availability_end, delivery_start, delivery_end):
        self.item_id = item_id
        self.order_id = order_id
        self.product_id = product_id
        self.weight = float(weight)
        self.pickup_loc = pickup_loc
        self.delivery_loc = delivery_loc
        self.availability_window = (float(availability_start), float(availability_end))
        self.delivery_window = (float(delivery_start), float(delivery_end))
        if not math.isfinite(self.weight) or self.weight < 0:
            raise DataValidationError(f"Peso inválido no item {item_id!r}.")
        for name, (start, end) in (
            ("recolha", self.availability_window), ("entrega", self.delivery_window)
        ):
            if not math.isfinite(start) or not math.isfinite(end) or start > end:
                raise DataValidationError(f"Janela de {name} inválida no item {item_id!r}.")


class State:
    def __init__(self, vi, loc, time, load, picked, delivered, cost, parent=None, action=None):
        self.vi, self.loc, self.time, self.load = vi, loc, float(time), float(load)
        self.picked, self.delivered = frozenset(picked), frozenset(delivered)
        self.cost, self.parent, self.action = float(cost), parent, action


@dataclass
class SearchResult:
    routes: dict
    cost: float
    expanded: int
    seconds: float
    status: str


@dataclass
class CSPResult:
    assignment: dict
    routes: dict
    cost: float
    nodes: int
    backtracks: int
    seconds: float
    status: str


class Problem:
    def __init__(self, data_path="data_tiny/", exclude_status=("delivered",)):
        p = str(data_path)
        if not p.endswith(("/", "\\")):
            p += "/"
        try:
            self.locations = pd.read_csv(f"{p}locations.csv")
            self.products = pd.read_csv(f"{p}products.csv")
            self.orders = pd.read_csv(f"{p}orders.csv")
            self.items = pd.read_csv(
                f"{p}order_items.csv",
                parse_dates=["availability_start", "availability_end",
                             "delivery_start", "delivery_end"],
            )
            self.vehicles_df = pd.read_csv(f"{p}vehicles.csv")
            dm = pd.read_csv(f"{p}distance_matrix.csv")
        except (OSError, ValueError) as exc:
            raise DataValidationError(f"Não foi possível carregar os CSV em {p!r}: {exc}") from exc

        self._require_columns(self.locations, ["location_id", "location_type", "ref_id"], "locations")
        self._require_columns(self.products, ["product_id", "producer_id", "unit_weight_kg"], "products")
        self._require_columns(self.orders, ["order_id", "delivery_location_id", "status"], "orders")
        self._require_columns(self.items, ["order_item_id", "order_id", "product_id", "quantity",
                                           "availability_start", "availability_end",
                                           "delivery_start", "delivery_end"], "order_items")
        self._require_columns(self.vehicles_df, ["vehicle_id", "center_id", "capacity_kg",
                                                "avg_speed_kmh"], "vehicles")
        self._require_columns(dm, ["origin_location_id", "destination_location_id",
                                   "distance_km", "duration_min"], "distance_matrix")

        for df, key, name in [
            (self.locations, "location_id", "locations"),
            (self.products, "product_id", "products"),
            (self.orders, "order_id", "orders"),
            (self.items, "order_item_id", "order_items"),
            (self.vehicles_df, "vehicle_id", "vehicles"),
        ]:
            if df[key].isna().any() or df[key].duplicated().any():
                raise DataValidationError(f"{name}.{key} tem valores nulos ou duplicados.")

        self.dist = {}
        for r in dm.itertuples(index=False):
            km, mins = float(r.distance_km), float(r.duration_min)
            if not math.isfinite(km) or not math.isfinite(mins) or km < 0 or mins < 0:
                raise DataValidationError("A matriz contém distâncias/tempos negativos ou não finitos.")
            key = (r.origin_location_id, r.destination_location_id)
            if key in self.dist:
                raise DataValidationError(f"Par duplicado na matriz de distâncias: {key!r}.")
            self.dist[key] = (km, mins)

        self.loc_id = {}
        for r in self.locations.itertuples(index=False):
            key = (r.location_type, r.ref_id)
            if key in self.loc_id:
                raise DataValidationError(f"Referência de localização duplicada: {key!r}.")
            self.loc_id[key] = r.location_id

        self.vehicles = self._load_vehicles()
        if not self.vehicles:
            raise DataValidationError("Não existem veículos.")
        self.requests = self._load_requests(exclude_status)
        self.req_by_id = {r.item_id: r for r in self.requests}
        self.veh_by_id = {v.vehicle_id: v for v in self.vehicles}
        self.depot = self.vehicles[0].depot_loc
        self._validate_travel_pairs()

    @staticmethod
    def _require_columns(df, columns, name):
        missing = sorted(set(columns) - set(df.columns))
        if missing:
            raise DataValidationError(f"{name}: faltam colunas {missing}.")

    def _location(self, typ, ref):
        try:
            return self.loc_id[(typ, ref)]
        except KeyError as exc:
            raise DataValidationError(f"Não existe localização para ({typ!r}, {ref!r}).") from exc

    def _load_vehicles(self):
        out = []
        for r in self.vehicles_df.itertuples(index=False):
            refrigerated = getattr(r, "refrigerated", False)
            if pd.isna(refrigerated):
                refrigerated = False
            elif isinstance(refrigerated, str):
                refrigerated = refrigerated.strip().lower() in {"1", "true", "yes", "sim"}
            out.append(Vehicle(
                r.vehicle_id, r.capacity_kg, r.avg_speed_kmh,
                self._location("collection_center", r.center_id), refrigerated
            ))
        return out

    def _load_requests(self, exclude_status):
        merged = self.items.merge(
            self.products[["product_id", "producer_id", "unit_weight_kg"]],
            on="product_id", how="left", validate="many_to_one",
        ).merge(
            self.orders[["order_id", "delivery_location_id", "status"]],
            on="order_id", how="left", validate="many_to_one",
        )
        if merged[["producer_id", "delivery_location_id", "status", "unit_weight_kg"]].isna().any().any():
            raise DataValidationError("Há itens sem produto, encomenda, peso ou destino associado.")
        merged = merged[~merged["status"].isin(exclude_status)].copy()
        if merged.empty:
            self.t0 = pd.Timestamp("1970-01-01")
            return []
        if merged[["availability_start", "availability_end", "delivery_start", "delivery_end"]].isna().any().any():
            raise DataValidationError("Há janelas temporais vazias.")
        self.t0 = merged["availability_start"].min()
        def mins(ts):
            return (ts - self.t0).total_seconds() / 60.0
        out = []
        for r in merged.itertuples(index=False):
            qty, unit = float(r.quantity), float(r.unit_weight_kg)
            if not math.isfinite(qty) or qty < 0 or not math.isfinite(unit) or unit < 0:
                raise DataValidationError(f"Quantidade/peso unitário inválido no item {r.order_item_id!r}.")
            out.append(Request(
                r.order_item_id, r.order_id, r.product_id, qty * unit,
                self._location("producer", r.producer_id),
                self._location("delivery_location", r.delivery_location_id),
                mins(r.availability_start), mins(r.availability_end),
                mins(r.delivery_start), mins(r.delivery_end),
            ))
        return out

    def _validate_travel_pairs(self):
        required = {v.depot_loc for v in self.vehicles}
        for r in self.requests:
            required.update((r.pickup_loc, r.delivery_loc))
        missing = [(a, b) for a in required for b in required
                   if a != b and (a, b) not in self.dist]
        if missing:
            raise DataValidationError(
                f"A matriz não contém {len(missing)} ligações necessárias; exemplo: {missing[:5]}"
            )

    def travel(self, a, b):
        if a == b:
            return 0.0, 0.0
        try:
            d, t = self.dist[(a, b)]
        except KeyError as exc:
            raise DataValidationError(f"Sem distância/tempo de {a!r} para {b!r}.") from exc
        return d, t

    def _simulate(self, route, vehicle):
        loc, t, load, km = vehicle.depot_loc, 0.0, 0.0, 0.0
        picked, delivered = set(), set()
        for kind, item in route:
            if kind not in {"P", "D"} or item not in self.req_by_id:
                return False, km
            r = self.req_by_id[item]
            dest = r.pickup_loc if kind == "P" else r.delivery_loc
            d, travel_min = self.travel(loc, dest)
            km += d
            t += travel_min
            if kind == "P":
                if item in picked:
                    return False, km
                t = max(t, r.availability_window[0])
                if t > r.availability_window[1] + EPS:
                    return False, km
                load += r.weight
                if load > vehicle.capacity + EPS:
                    return False, km
                picked.add(item)
            else:
                if item not in picked or item in delivered:
                    return False, km
                t = max(t, r.delivery_window[0])
                if t > r.delivery_window[1] + EPS:
                    return False, km
                load -= r.weight
                if load < -EPS:
                    return False, km
                delivered.add(item)
            loc = dest
        if picked != delivered:
            return False, km
        if route:
            km += self.travel(loc, vehicle.depot_loc)[0]
        return True, km

    def route_feasibility_checker(self, route, vehicle):
        return self._simulate(route, vehicle)[0]

    def cost_function(self, route, vehicle):
        ok, km = self._simulate(route, vehicle)
        return km if ok else math.inf

    def solution_cost(self, routes):
        total = 0.0
        for vid, route in routes.items():
            if vid not in self.veh_by_id:
                return math.inf
            c = self.cost_function(route, self.veh_by_id[vid])
            if not math.isfinite(c):
                return math.inf
            total += c
        return total

    def validate_solution(self, routes):
        """Validação independente: cobertura exata, viabilidade e custo finito."""
        errors, seen = [], []
        unknown = set(routes) - set(self.veh_by_id)
        if unknown:
            errors.append(f"IDs de veículo desconhecidos: {unknown}")
        for vid, route in routes.items():
            if vid not in self.veh_by_id:
                continue
            ok, _ = self._simulate(route, self.veh_by_id[vid])
            if not ok:
                errors.append(f"Rota inviável para o veículo {vid!r}.")
            seen.extend(item for kind, item in route if kind == "D")
        if sorted(seen, key=str) != sorted(self.req_by_id, key=str):
            errors.append("Os itens entregues não correspondem exatamente aos pedidos ativos.")
        return {"valid": not errors, "errors": errors,
                "cost_km": self.solution_cost(routes) if not errors else math.inf}

    def is_complete(self, routes):
        seen = [i for route in routes.values() for k, i in route if k == "D"]
        return len(seen) == len(self.req_by_id) and set(seen) == set(self.req_by_id)

    def h_admissible(self, vi, loc, picked, delivered):
        """Limite inferior conservador; só é admissível sob matriz métrica e modelo indicado."""
        km = lambda a, b: self.travel(a, b)[0]
        best = 0.0
        for r in self.requests:
            if r.item_id in delivered:
                continue
            if r.item_id in picked:
                lb = km(loc, r.delivery_loc) + km(r.delivery_loc, self.depot)
            else:
                direct = km(r.pickup_loc, r.delivery_loc)
                from_current = km(loc, r.pickup_loc) + direct + km(r.delivery_loc, self.depot)
                from_depot = km(self.depot, r.pickup_loc) + direct + km(r.delivery_loc, self.depot)
                lb = min(from_current, from_depot) if vi < len(self.vehicles) - 1 else from_current
            best = max(best, lb)
        return best

    def h_informative(self, vi, loc, picked, delivered):
        """Heurística de orientação não admissível: não usar para afirmar optimalidade."""
        km = lambda a, b: self.travel(a, b)[0]
        total, nearest = 0.0, math.inf
        for r in self.requests:
            if r.item_id in delivered:
                continue
            if r.item_id in picked:
                total += km(loc, r.delivery_loc)
                nearest = min(nearest, km(loc, r.delivery_loc))
            else:
                total += km(r.pickup_loc, r.delivery_loc)
                nearest = min(nearest, km(loc, r.pickup_loc))
        return km(loc, self.depot) if nearest == math.inf else total + nearest


def _dead(p, s):
    if s.vi >= len(p.vehicles):
        return False
    for i in s.picked - s.delivered:
        r = p.req_by_id[i]
        if max(s.time + p.travel(s.loc, r.delivery_loc)[1],
               r.delivery_window[0]) > r.delivery_window[1] + EPS:
            return True
    if s.vi == len(p.vehicles) - 1:
        for r in p.requests:
            if r.item_id not in s.picked:
                if s.time + p.travel(s.loc, r.pickup_loc)[1] > r.availability_window[1] + EPS:
                    return True
    return False


def _successors(p, s):
    v = p.vehicles[s.vi]
    onboard = s.picked - s.delivered
    out = []
    for r in p.requests:
        i = r.item_id
        if i in s.picked or s.load + r.weight > v.capacity + EPS:
            continue
        d, m = p.travel(s.loc, r.pickup_loc)
        t = max(s.time + m, r.availability_window[0])
        if t <= r.availability_window[1] + EPS:
            out.append(State(s.vi, r.pickup_loc, t, s.load + r.weight,
                             s.picked | {i}, s.delivered, s.cost + d, s, ("P", i)))
    for i in onboard:
        r = p.req_by_id[i]
        d, m = p.travel(s.loc, r.delivery_loc)
        t = max(s.time + m, r.delivery_window[0])
        if t <= r.delivery_window[1] + EPS:
            out.append(State(s.vi, r.delivery_loc, t, s.load - r.weight,
                             s.picked, s.delivered | {i}, s.cost + d, s, ("D", i)))
    if not onboard:
        d = p.travel(s.loc, v.depot_loc)[0]
        if len(s.delivered) == len(p.requests):
            out.append(State(len(p.vehicles), v.depot_loc, 0, 0, s.picked,
                             s.delivered, s.cost + d, s, ("CLOSE", None)))
        elif s.vi + 1 < len(p.vehicles):
            nxt = p.vehicles[s.vi + 1]
            out.append(State(s.vi + 1, nxt.depot_loc, 0, 0, s.picked,
                             s.delivered, s.cost + d, s, ("CLOSE", None)))
    return [c for c in out if not _dead(p, c)]


def _routes_from(p, goal):
    routes = {v.vehicle_id: [] for v in p.vehicles}
    s = goal
    while s.parent is not None:
        kind, item = s.action
        if kind != "CLOSE":
            routes[p.vehicles[s.parent.vi].vehicle_id].insert(0, (kind, item))
        s = s.parent
    return routes


def informed_search(p, algorithm="astar", heuristic="admissible", w=1.0,
                    max_expansions=50_000):
    """Greedy ou A*. Retorna status solved/no_solution/limit."""
    if algorithm not in {"greedy", "astar"}:
        raise ValueError("algorithm deve ser 'greedy' ou 'astar'.")
    if heuristic not in {"admissible", "informative"}:
        raise ValueError("heuristic deve ser 'admissible' ou 'informative'.")
    if w < 0 or not math.isfinite(w):
        raise ValueError("w deve ser finito e não negativo.")
    if max_expansions < 0:
        raise ValueError("max_expansions não pode ser negativo.")
    started, tie = perf_counter(), itertools.count()
    n = len(p.vehicles)
    if not p.requests:
        return SearchResult({v.vehicle_id: [] for v in p.vehicles}, 0.0, 0,
                            perf_counter() - started, "solved")
    h = p.h_admissible if heuristic == "admissible" else p.h_informative
    def priority(s):
        hv = h(s.vi, s.loc, s.picked, s.delivered) if s.vi < n else 0.0
        return hv if algorithm == "greedy" else s.cost + w * hv
    root = State(0, p.vehicles[0].depot_loc, 0, 0, set(), set(), 0)
    frontier = [(priority(root), 0, next(tie), root)]
    # Dominância: para a mesma configuração, um estado com custo e tempo menores
    # domina o outro. A chave inclui carga derivável dos conjuntos, não é preciso repeti-la.
    best = {}
    expanded = 0
    while frontier:
        if expanded >= max_expansions:
            return SearchResult({}, math.inf, expanded, perf_counter() - started, "limit")
        _, _, _, s = heapq.heappop(frontier)
        if s.vi == n:
            routes = _routes_from(p, s)
            check = p.validate_solution(routes)
            if check["valid"]:
                return SearchResult(routes, check["cost_km"], expanded,
                                    perf_counter() - started, "solved")
            continue
        key = (s.vi, s.loc, s.picked, s.delivered)
        old = best.get(key)
        if old is not None and old[0] <= s.cost + EPS and old[1] <= s.time + EPS:
            continue
        best[key] = (s.cost, s.time)
        expanded += 1
        for child in _successors(p, s):
            heapq.heappush(frontier, (priority(child),
                                      -(len(child.picked) + len(child.delivered)),
                                      next(tie), child))
    return SearchResult({}, math.inf, expanded, perf_counter() - started, "no_solution")


def _insertions(route, item):
    """Inserções P antes de D; as posições são geradas sem alterar a rota original."""
    for i in range(len(route) + 1):
        for j in range(i + 1, len(route) + 2):
            yield route[:i] + [("P", item)] + route[i:j-1] + [("D", item)] + route[j-1:]


def hill_climbing(p, routes, max_iter=500):
    """Hill climbing de melhor melhoria; só aceita movimentos viáveis e estritamente melhores."""
    routes = {v: list(r) for v, r in routes.items()}
    for v in p.vehicles:
        routes.setdefault(v.vehicle_id, [])
    validation = p.validate_solution(routes)
    if not validation["valid"]:
        raise ValueError("A solução inicial do Hill Climbing é inválida: " +
                         "; ".join(validation["errors"]))
    veh = p.veh_by_id
    costs = {v: p.cost_function(r, veh[v]) for v, r in routes.items()}
    history = [sum(costs.values())]
    for _ in range(max_iter):
        best_gain, best_move = EPS, None
        for req in p.requests:
            item = req.item_id
            src = next((v for v, rt in routes.items() if any(i == item for _, i in rt)), None)
            if src is None:
                continue
            src_wo = [step for step in routes[src] if step[1] != item]
            src_wo_cost = p.cost_function(src_wo, veh[src])
            for dst in routes:
                base = src_wo if dst == src else routes[dst]
                old = costs[src] if src == dst else costs[src] + costs[dst]
                for cand in _insertions(base, item):
                    new_dst = p.cost_function(cand, veh[dst])
                    if not math.isfinite(new_dst):
                        continue
                    new = new_dst if src == dst else src_wo_cost + new_dst
                    gain = old - new
                    if gain > best_gain:
                        best_gain = gain
                        best_move = (src, dst, src_wo, cand, src_wo_cost, new_dst)
        if best_move is None:
            break
        src, dst, src_wo, cand, c_src, c_dst = best_move
        if src != dst:
            routes[src], costs[src] = src_wo, c_src
        routes[dst], costs[dst] = cand, c_dst
        history.append(sum(costs.values()))
    if not p.validate_solution(routes)["valid"]:
        raise RuntimeError("Hill Climbing produziu uma solução inválida.")
    return routes, history


def find_sequence(p, vehicle, ids, cap=20_000):
    """Encontra uma sequência viável por DFS; None significa falha dentro do orçamento."""
    ids = list(dict.fromkeys(ids))
    budget, n_stops = [cap], 2 * len(ids)
    if not ids:
        return []
    def rec(route, loc, t, load, picked, delivered):
        if budget[0] <= 0:
            return None
        budget[0] -= 1
        if len(route) == n_stops:
            return list(route) if picked == delivered else None
        candidates = []
        for i in ids:
            r = p.req_by_id[i]
            if i not in picked:
                if load + r.weight > vehicle.capacity + EPS:
                    continue
                d, m = p.travel(loc, r.pickup_loc)
                arrival = max(t + m, r.availability_window[0])
                if arrival <= r.availability_window[1] + EPS:
                    candidates.append((r.availability_window[1], d, "P", i,
                                       r.pickup_loc, arrival, load + r.weight))
            elif i not in delivered:
                d, m = p.travel(loc, r.delivery_loc)
                arrival = max(t + m, r.delivery_window[0])
                if arrival <= r.delivery_window[1] + EPS:
                    candidates.append((r.delivery_window[1], d, "D", i,
                                       r.delivery_loc, arrival, load - r.weight))
        for _, _, kind, i, nloc, arrival, nload in sorted(candidates, key=lambda x: (x[0], x[1])):
            route.append((kind, i))
            result = rec(route, nloc, arrival, nload,
                         picked | {i} if kind == "P" else picked,
                         delivered | {i} if kind == "D" else delivered)
            if result is not None:
                return result
            route.pop()
        return None
    return rec([], vehicle.depot_loc, 0.0, 0.0, frozenset(), frozenset())


def solve_csp(p, use_mrv=True, use_forward_checking=True, use_lcv=True,
              max_backtracks=20_000):
    """CSP com backtracking, MRV, forward checking e LCV."""
    started, cache = perf_counter(), {}
    stats = {"nodes": 0, "bt": 0}
    def seq(vid, ids):
        key = (vid, frozenset(ids))
        if key not in cache:
            cache[key] = find_sequence(p, p.veh_by_id[vid], list(key[1])) if key[1] else []
        return cache[key]
    def km(vid, ids):
        route = seq(vid, ids)
        return None if route is None else p.cost_function(route, p.veh_by_id[vid])
    domains = {r.item_id: [v.vehicle_id for v in p.vehicles
                           if seq(v.vehicle_id, [r.item_id]) is not None] for r in p.requests}
    if any(not domain for domain in domains.values()):
        return CSPResult({}, {}, math.inf, 0, 0, perf_counter() - started, "no_solution")
    def members(assign, vid):
        return [i for i, v in assign.items() if v == vid]
    def backtrack(assign, doms):
        if len(assign) == len(doms):
            return dict(assign)
        free = [i for i in doms if i not in assign]
        if use_mrv:
            item = min(free, key=lambda x: (len(doms[x]),
                      p.req_by_id[x].delivery_window[1] - p.req_by_id[x].delivery_window[0]))
        else:
            item = free[0]
        values = list(doms[item])
        if use_lcv:
            def extra(vid):
                group = members(assign, vid)
                before, after = km(vid, group), km(vid, group + [item])
                return math.inf if after is None else after - (before or 0.0)
            values.sort(key=extra)
        for vid in values:
            stats["nodes"] += 1
            group = members(assign, vid) + [item]
            if seq(vid, group) is None:
                stats["bt"] += 1
                if stats["bt"] > max_backtracks:
                    return None
                continue
            assign[item] = vid
            new_doms, ok = doms, True
            if use_forward_checking:
                new_doms = {k: list(vs) for k, vs in doms.items()}
                for other in new_doms:
                    if other in assign or vid not in new_doms[other]:
                        continue
                    if seq(vid, group + [other]) is None:
                        new_doms[other].remove(vid)
                        if not new_doms[other]:
                            ok = False
                            break
            result = backtrack(assign, new_doms) if ok else None
            if result is not None:
                return result
            del assign[item]
            stats["bt"] += 1
            if stats["bt"] > max_backtracks:
                return None
        return None
    if not p.requests:
        routes = {v.vehicle_id: [] for v in p.vehicles}
        return CSPResult({}, routes, 0.0, 0, 0, perf_counter() - started, "solved")
    assignment = backtrack({}, domains)
    if assignment is None:
        status = "limit" if stats["bt"] > max_backtracks else "no_solution"
        return CSPResult({}, {}, math.inf, stats["nodes"], stats["bt"],
                         perf_counter() - started, status)
    routes = {v.vehicle_id: (seq(v.vehicle_id, members(assignment, v.vehicle_id)) or [])
              for v in p.vehicles}
    validation = p.validate_solution(routes)
    if not validation["valid"]:
        return CSPResult(assignment, routes, math.inf, stats["nodes"], stats["bt"],
                         perf_counter() - started, "invalid")
    return CSPResult(assignment, routes, validation["cost_km"], stats["nodes"],
                     stats["bt"], perf_counter() - started, "solved")


if __name__ == "__main__":
    problem = Problem("data_tiny/")
    print(f"{len(problem.requests)} pedidos, {len(problem.vehicles)} veículos")
    for algo, hname, weight in [
        ("greedy", "admissible", 1), ("greedy", "informative", 1),
        ("astar", "admissible", 1), ("astar", "informative", 1),
        ("astar", "informative", 2),
    ]:
        result = informed_search(problem, algo, hname, w=weight, max_expansions=30_000)
        print(f"{algo:6s} {hname:12s} w={weight}: {result.status:10s} "
              f"custo={result.cost:8.2f} km expandidos={result.expanded:6d} "
              f"({result.seconds:.2f}s)")
        if result.status == "solved":
            print("  validação:", problem.validate_solution(result.routes)["valid"])
    csp = solve_csp(problem)
    print(f"CSP: {csp.status}, custo={csp.cost:.2f} km, "
          f"retrocessos={csp.backtracks}, nós={csp.nodes}")