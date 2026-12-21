# multi_agent_pipeline_lb_5.py
# Лабораторная работа №5: Локальный поиск в гибридных подходах
# Хост-алгоритм: ACO (сильнейший метод ЛБ4, mean 0.0242 на кэш-оракуле) —
# вариант «Б»: рой с феромонами на уровнях генов работает в генотипах ЛБ5,
# локальный поиск (3 спуска x 3 схемы встраивания) уточняет элитных муравьёв.
# ГА-хост (run_host) сохранён для сравнения, но эксперименты A/B идут на ACO.

from __future__ import annotations

import math
import time
import json
import random
import requests
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

import simulator_body
from config import CFG

GENE_ORDER = list(CFG.SPACE.keys())
GENE_IDS = {g: i for i, g in enumerate(GENE_ORDER)}

# Общий набор конфигураций встраивания и спуска
CONFIGS = [("none", "-")] + [
    (m, d) for m in ("end", "every", "stagnation")
    for d in ("greedy", "stochastic", "first")
]


#%%
# Критик (проверка допустимости кандидата)

def critic(msg: dict) -> Tuple[bool, str, Optional[dict]]:
    if not isinstance(msg, dict):
        return False, "not_dict", None
    for f in ["kind", "agent", "problem", "candidate", "bid"]:
        if f not in msg:
            return False, f"missing_{f}", None
    if msg["kind"] != "proposal" or msg["problem"] != CFG.PROBLEM_NAME:
        return False, "wrong_kind_problem", None
    if not (0 <= msg["bid"] <= 1):
        return False, "bid_out_of_range", None
    c = msg["candidate"]
    valid_c = {}
    for k, rules in CFG.SPACE.items():
        if k not in c:
            return False, f"missing_param_{k}", None
        val = c[k]
        if rules["type"] == "int":
            if not isinstance(val, int) or isinstance(val, bool) \
               or not (rules["min"] <= val <= rules["max"]):
                return False, f"invalid_{k}", None
        else:
            if not isinstance(val, (int, float)) or isinstance(val, bool) \
               or not (rules["min"] <= val <= rules["max"]):
                return False, f"invalid_{k}", None
        valid_c[k] = val
    return True, "ok", valid_c


#%%
# Оракул (с кэшем и параллельным вычислением)

class BatchOracle:
    def __init__(self, fn, n_jobs=4):
        self.fn = fn
        self.cache = {}
        self.calls = 0
        self.n_jobs = n_jobs

    def evaluate(self, c):
        key = tuple(sorted(c.items()))
        if key not in self.cache:
            self.cache[key] = self.fn(c)
            self.calls += 1
        return self.cache[key]

    def evaluate_many(self, configs):
        todo, seen = [], set()
        for c in configs:
            key = tuple(sorted(c.items()))
            if key not in self.cache and key not in seen:
                seen.add(key)
                todo.append((key, c))
        if todo:
            if self.n_jobs > 1 and len(todo) > 1:
                with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
                    results = list(ex.map(lambda x: self.fn(x[1]), todo))
                for (key, _), res in zip(todo, results):
                    self.cache[key] = res
            else:
                for key, c in todo:
                    self.cache[key] = self.fn(c)
            self.calls += len(todo)
        return [self.cache[tuple(sorted(c.items()))] for c in configs]

    def save_table(self, path):
        rows = []
        for k, v in self.cache.items():
            row = dict(k)
            row.update(v)
            rows.append(row)
        if rows:
            pd.DataFrame(rows).to_csv(path, index=False)


#%%
# Списки допустимых значений каждого параметра

class Genes:
    def __init__(self, lists):
        assert set(lists.keys()) == set(GENE_ORDER)
        self.lists = {n: list(lists[n]) for n in GENE_ORDER}
        self.sizes = [len(self.lists[n]) for n in GENE_ORDER]

    def decode(self, geno):
        return {n: self.lists[n][i] for n, i in zip(GENE_ORDER, geno)}

    def random_geno(self, rng):
        return tuple(rng.randrange(s) for s in self.sizes)

    def neighbors(self, geno):
        out = []
        for d, s in enumerate(self.sizes):
            for v in range(s):
                if v != geno[d]:
                    out.append((d, geno[d], v, geno[:d] + (v,) + geno[d + 1:]))
        return out

    def all_genos(self):
        return itertools.product(*[range(s) for s in self.sizes])


class GenoEval:
    def __init__(self, oracle, genes):
        self.oracle = oracle
        self.genes = genes
        self.gcache = {}
        self.touched = set()

    def f(self, g):
        if g not in self.gcache:
            c = self.genes.decode(g)
            res = self.oracle.evaluate(c)
            self.gcache[g] = float(res["F"]) if isinstance(res, dict) else float(res)
            self.touched.add(tuple(sorted(c.items())))
        return self.gcache[g]

    def f_many(self, genos):
        miss = [g for g in dict.fromkeys(genos) if g not in self.gcache]
        if miss:
            configs = [self.genes.decode(g) for g in miss]
            results = self.oracle.evaluate_many(configs)
            for g, res in zip(miss, results):
                self.gcache[g] = float(res["F"]) if isinstance(res, dict) else float(res)
                self.touched.add(tuple(sorted(self.genes.decode(g).items())))
        return [self.gcache[g] for g in genos]

    def phenotype(self, g):
        return tuple(sorted(self.genes.decode(g).items()))


# Функция оценки на основе симулятора

def make_eval_fn(g, cap: int, base_hr: float, gamma, hm):
    def eval_fn(candidate: dict) -> dict:
        K = int(max(2, min(512, round(float(candidate.get("hint_k", 32))))))
        alpha = float(max(0.0, min(1.0, candidate.get("hybrid_alpha", 0.5))))
        T = float(max(0.1, min(60.0, candidate.get("hint_period_s", 5.0))))
        rrf_k = int(max(10, min(100, round(float(candidate.get("rrf_k", 60))))))
        vote_w = float(max(0.0, min(1.0, candidate.get("vote_w", 0.5))))
        sim_args = SimpleNamespace(
            seed=42, warmup_frac=0.0, ttl_s=3.0, t_hit_us=0.1, t_miss_us=100.0,
            hint_k=K, hybrid_mode=hm, hybrid_alpha=alpha,
            hint_period_s=T, hint_latency_s=0.0, rrf_k=rrf_k, vote_w=vote_w,
        )
        result = simulator_body.simulate_one(g, "H-LRU", cap, sim_args)
        hr = result["hit_ratio"]
        cost = gamma * (CFG.FRAC / max(T, 0.05))
        F = (hr - base_hr) - cost
        return {"F": F, "hit_ratio": hr, "base_hr": base_hr, "cost": cost}
    return eval_fn


# Прогрев сетки

def warmup_grid(oracle: BatchOracle, genes_lists: Dict[str, List], desc: str = "grid") -> int:
    all_combos = list(itertools.product(*[genes_lists[g] for g in GENE_ORDER]))
    todo = [dict(zip(GENE_ORDER, combo)) for combo in all_combos
            if tuple(sorted(dict(zip(GENE_ORDER, combo)).items())) not in oracle.cache]
    if not todo:
        print(f"  [{desc}] Все {len(all_combos)} точек уже в кэше")
        return 0
    # Полная сетка (98010 точек) при ~0.8с/вызов = ~21ч. Алгоритмы исследуют лениво
    # через кэш оракула; прогрев ограничиваем выборкой для разнообразия стартов.
    max_points = 400
    if len(todo) > max_points:
        import random as _r
        todo = _r.Random(42).sample(todo, max_points)
        print(f"  [{desc}] Прогрев {max_points} из {len(all_combos)} точек (выборка)...")
    else:
        print(f"  [{desc}] Прогрев {len(todo)} из {len(all_combos)} точек...")
    total = 0
    with ThreadPoolExecutor(max_workers=oracle.n_jobs) as ex:
        futures = {ex.submit(oracle.fn, c): c for c in todo}
        for future in tqdm(as_completed(futures), total=len(todo),
                           desc=f"  {desc}", leave=False):
            c = futures[future]
            key = tuple(sorted(c.items()))
            oracle.cache[key] = future.result()
            oracle.calls += 1
            total += 1
    return total


#%%
# Генератор стартовых точек от LLM с полным журналом

class OllamaStartAgent:

    def __init__(self, model: str = CFG.OLLAMA_MODEL,
                 url: str = CFG.OLLAMA_URL,
                 timeout: int = CFG.OLLAMA_TIMEOUT):
        self.model = model
        self.url = url
        self.timeout = timeout
        self.use_real_llm = self._check_ollama()
        self.stats = {
            "mode": "ollama" if self.use_real_llm else "mock_fallback",
            "llm_calls": 0, "llm_successes": 0, "llm_failures": 0,
            "fallback_to_random": 0, "total_points_generated": 0,
        }
        self.llm_log: List[Dict[str, Any]] = []

        if self.use_real_llm:
            print(f"[OllamaStartAgent] Ollama доступна, использую модель: {self.model}")
        else:
            print("[OllamaStartAgent] Ollama недоступна, использую заглушку/random")

    def _check_ollama(self) -> bool:
        try:
            base_url = self.url.replace("/api/generate", "")
            response = requests.get(f"{base_url}/api/tags", timeout=5)
            response.raise_for_status()
            models = [m["name"] for m in response.json().get("models", [])]
            return self.model in models
        except Exception:
            return False

    def _call_llm(self, prompt: str, step: int = 0) -> Optional[str]:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for attempt in range(1, 3):
            try:
                t0 = time.time()
                response = requests.post(
                    self.url,
                    json={
                        "model": self.model, "prompt": prompt, "stream": False,
                        "keep_alive": -1,
                        "options": {"temperature": 0.9, "seed": 42 + step,
                                    "num_predict": 300},
                    },
                    timeout=self.timeout,
                )
                response.raise_for_status()
                text = response.json().get("response", "")
                print(f"  [LLM] ответ за {time.time() - t0:.1f} с")
                self.llm_log.append({
                    "ts": ts, "model": self.model,
                    "prompt": prompt, "response": text,
                    "accepted": True, "reason": "ok",
                })
                return text
            except requests.exceptions.RequestException as e:
                print(f"  [LLM] Попытка {attempt}/2 не удалась: {type(e).__name__}")
                if attempt < 2:
                    time.sleep(2 ** attempt)

        self.stats["llm_failures"] += 1
        self.llm_log.append({
            "ts": ts, "model": self.model,
            "prompt": prompt, "response": None,
            "accepted": False, "reason": f"request_error: {type(e).__name__}",
        })
        return None

    def _build_start_prompt(self, n: int, space: Dict[str, Any]) -> str:
        prompt = ("Ты — генератор стартовых точек для оптимизации параметров "
                  "гибридной политики кэша ОС.\nПараметры:\n")
        for param, rules in space.items():
            type_desc = "целое число" if rules["type"] == "int" else "число"
            prompt += f"- {param}: {type_desc} от {rules['min']} до {rules['max']}\n"
        prompt += (
            f"\nПредложи {n} РАЗНЫХ перспективных конфигураций.\n"
            'Ответь СТРОГО JSON: {"proposals": [{"hint_period_s": 5.0, "hint_k": 32, '
            '"hybrid_alpha": 0.5, "rrf_k": 60, "vote_w": 0.5}, ...]}\n'
            "Важно: hint_k и rrf_k должны быть ЦЕЛЫМИ числами. "
            "Старайся предлагать максимально разнообразные значения."
        )
        return prompt

    def get_gene_values(self, gene: str, n_values: int,
                        space: Dict[str, Any]) -> Tuple[List[Any], Dict[str, int]]:
        rules = space[gene]
        kind = "целые числа" if rules["type"] == "int" else "вещественные числа"
        context = self._build_start_prompt(n_values, space)
        prompt = (
            f"{context}\n\n"
            f"Сейчас работаем ТОЛЬКО с параметром '{gene}'.\n"
            f"Диапазон: от {rules['min']} до {rules['max']} ({kind}).\n"
            f"Предложи {n_values} РАЗНЫХ перспективных значений для '{gene}'.\n"
            'Ответь СТРОГО JSON: {"values": [...]}\n'
            f"Значения должны быть {kind} и лежать в указанном диапазоне."
        )
        stats = {"llm_calls": 1, "accepted": 0, "rejected": 0}
        vals: List[Any] = []

        response = self._call_llm(prompt, step=GENE_IDS[gene])
        if response:
            start, end = response.find('{'), response.rfind('}') + 1
            if start >= 0 and end > start:
                try:
                    raw = json.loads(response[start:end]).get("values", [])
                except json.JSONDecodeError:
                    raw = []
                for v in raw:
                    if not isinstance(v, (int, float)) or isinstance(v, bool):
                        stats["rejected"] += 1
                        continue
                    if not (rules["min"] <= v <= rules["max"]):
                        stats["rejected"] += 1
                        continue
                    if rules["type"] == "int":
                        v = int(round(v))
                    else:
                        v = round(float(v), 3)
                    if v not in vals:
                        vals.append(v)
                        stats["accepted"] += 1
        return vals[:n_values], stats

    def get_stats(self) -> dict:
        return {**self.stats, "log_entries": len(self.llm_log)}


# Стартовые генотипы от LLM (по одному значению на ген)

def llm_start_genos(svc: OllamaStartAgent, genes: Genes,
                    n_per_gene: int = 3, tag0: int = 0) -> Tuple[List[tuple], Dict]:
    all_lists: Dict[str, List] = {}
    stats = {"llm_calls": 0, "llm_successes": 0, "fallback_to_random": 0,
             "rejected_values": 0}
    rng = random.Random(f"llm-{tag0}")

    for gene in GENE_ORDER:
        vals, agent_stats = svc.get_gene_values(gene, n_per_gene, CFG.SPACE)
        stats["llm_calls"] += agent_stats.get("llm_calls", 0)
        stats["rejected_values"] += agent_stats.get("rejected", 0)
        if len(vals) >= 2:
            stats["llm_successes"] += 1
        if len(vals) < 2:
            pool = [v for v in genes.lists[gene] if v not in vals]
            rng.shuffle(pool)
            need = min(n_per_gene - len(vals), len(pool))
            vals.extend(pool[:need])
            stats["fallback_to_random"] += 1
        all_lists[gene] = vals[:n_per_gene]

    genos = []
    for combo in itertools.product(*[all_lists[g] for g in GENE_ORDER]):
        try:
            geno = tuple(genes.lists[g].index(v) for g, v in zip(GENE_ORDER, combo))
            genos.append(geno)
        except ValueError:
            continue
    return genos, stats


#%%
# Генетический алгоритм

def crossover(p1, p2, rng):
    cut = rng.randrange(1, len(p1))
    return p1[:cut] + p2[cut:], p2[:cut] + p1[cut:]


def mutate(g, sizes, pm, rng):
    out = list(g)
    for d, s in enumerate(sizes):
        if s > 1 and rng.random() < pm:
            v = rng.randrange(s - 1)
            out[d] = v + (v >= g[d])
    return tuple(out)


def tournament(P, F, k, rng):
    idx = [rng.randrange(len(P)) for _ in range(k)]
    return P[max(idx, key=lambda i: F[i])]


def convergence_generation(best_so_far, tol=0.01):
    b = np.asarray(best_so_far)
    thr = b[-1] - tol * max(abs(b[-1]), 1e-12)
    return int(np.argmax(b >= thr)) + 1


#%%
# Спуски локального поиска

@dataclass
class LSResult:
    x: tuple
    f: float
    improvements: int = 0
    checks: int = 0
    infeasible: int = 0
    seconds: float = 0.0
    trace: List[float] = field(default_factory=list)

    @property
    def worsened(self) -> int:
        t = self.trace
        return sum(1 for i in range(1, len(t)) if t[i] < t[i - 1] - CFG.EPS)


def _is_feasible(ev: GenoEval, g: tuple) -> bool:
    msg = {"kind": "proposal", "agent": "ls", "problem": CFG.PROBLEM_NAME,
           "candidate": ev.genes.decode(g), "bid": 0.5}
    ok, _, _ = critic(msg)
    return ok


def _best_feasible_improving(ev: GenoEval, nb: List[tuple], fs: List[float], fx: float):
    bad = 0
    for i in np.argsort(-np.asarray(fs), kind="stable"):
        if fs[i] <= fx + CFG.EPS:
            return None, bad
        if _is_feasible(ev, nb[i][3]):
            return (nb[i][3], float(fs[i])), bad
        bad += 1
    return None, bad


def descend_greedy(ev: GenoEval, x: tuple, _rng: Optional[random.Random] = None,
                   max_steps: int = 10_000) -> LSResult:
    t0 = time.time()
    r = LSResult(x=x, f=ev.f(x))
    r.trace.append(r.f)
    for _ in range(max_steps):
        nb = ev.genes.neighbors(r.x)
        fs = ev.f_many([n[3] for n in nb])
        r.checks += len(nb)
        mv, bad = _best_feasible_improving(ev, nb, fs, r.f)
        r.infeasible += bad
        if mv is None:
            break
        r.x, r.f = mv
        r.improvements += 1
        r.trace.append(r.f)
    r.seconds = time.time() - t0
    return r


def descend_stochastic(ev: GenoEval, x: tuple, rng: random.Random,
                       max_checks: int = CFG.STOCH_BUDGET) -> LSResult:
    t0 = time.time()
    r = LSResult(x=x, f=ev.f(x))
    r.trace.append(r.f)
    while r.checks < max_checks:
        nb = ev.genes.neighbors(r.x)
        y = nb[rng.randrange(len(nb))][3]
        r.checks += 1
        fy = ev.f(y)
        if fy <= r.f + CFG.EPS:
            continue
        if not _is_feasible(ev, y):
            r.infeasible += 1
            continue
        r.x, r.f = y, fy
        r.improvements += 1
        r.trace.append(fy)
    r.seconds = time.time() - t0
    return r


def descend_first(ev: GenoEval, x: tuple, rng: random.Random,
                  max_checks: int = CFG.FIRST_BUDGET) -> LSResult:
    t0 = time.time()
    r = LSResult(x=x, f=ev.f(x))
    r.trace.append(r.f)
    improved = True
    while improved and r.checks < max_checks:
        improved = False
        nb = ev.genes.neighbors(r.x)
        order = list(range(len(nb)))
        rng.shuffle(order)
        for j in order:
            if r.checks >= max_checks:
                break
            y = nb[j][3]
            r.checks += 1
            fy = ev.f(y)
            if fy > r.f + CFG.EPS:
                if _is_feasible(ev, y):
                    r.x, r.f = y, fy
                    r.improvements += 1
                    r.trace.append(fy)
                    improved = True
                    break
                r.infeasible += 1
    r.seconds = time.time() - t0
    return r


DESCENTS = {
    "greedy": descend_greedy,
    "stochastic": descend_stochastic,
    "first": descend_first,
}


#%%
# ACO-хост с встраиванием локального поиска
#
# §12, вариант «Б»: сильнейший метод ЛБ4 (ACO, mean 0.0242 на кэш-оракуле)
# становится хост-алгоритмом ЛБ5, а локальный поиск (три спуска x три схемы
# встраивания) уточняет элитные муравьёв. ACO работает прямо в генотипах ЛБ5
# (дискретная сетка Genes), феромоны -- по уровням каждого гена -- та же схема,
# что и ACO в multi_agent_pipeline_lb_4.py (tau на уровнях, evaporation rho,
# элитное подкрепление), поэтому LS-окрестность Genes.neighbors() и критик
# применяются без изменений.

@dataclass
class AcoHostCfg:
    pop: int = 15                 # муравьёв в итерации (DEFAULT_POP_LB5)
    gens: int = 100               # итераций ACO (DEFAULT_GENS_LB5)
    rho: float = None            # испарение феромона (CFG.ACO_RHO)
    elite: int = 3               # элитных муравьёв для подкрепления
    q: float = 1.0               # масштаб подкрепления
    tau_min: float = 1e-6        # защита от вырождения феромона
    init_boost: float = 5.0      # подкрепление стартовых точек (LLM-старт)
    mode: str = "none"           # встраивание LS: none / end / every / stagnation
    descent: str = "greedy"      # спуск: greedy / stochastic / first
    ls_every: int = None         # из CFG.DEFAULT_LB5_LS_EVERY (5)
    stagn_gens: int = None       # из CFG.DEFAULT_LB5_STAGN_GENS (5)
    ls_top: int = None           # из CFG.DEFAULT_LB5_LS_TOP (1)


def run_aco_host(ev: GenoEval, cfg: AcoHostCfg, seed: int,
                 init: Optional[List[tuple]] = None) -> dict:
    # Параметры ACO и встраивания LS — из config.py (getattr с fallback, как в ЛБ3/ЛБ4)
    cfg.rho = getattr(CFG, "ACO_RHO", 0.1) if cfg.rho is None else cfg.rho
    cfg.ls_every = getattr(CFG, "DEFAULT_LB5_LS_EVERY", 5) if cfg.ls_every is None else cfg.ls_every
    cfg.stagn_gens = getattr(CFG, "DEFAULT_LB5_STAGN_GENS", 5) if cfg.stagn_gens is None else cfg.stagn_gens
    cfg.ls_top = getattr(CFG, "DEFAULT_LB5_LS_TOP", 1) if cfg.ls_top is None else cfg.ls_top
    rng = random.Random(f"aco-host-{seed}")
    desc_rng = random.Random(f"aco-ls-{seed}")
    descend = DESCENTS[cfg.descent]
    sizes = ev.genes.sizes

    # Феромон: tau[g][v] — вес уровня v гена g; стартовые точки (init, LLM-старт)
    # получают init_boost — как init_boost в ACO ЛБ4.
    tau = [np.ones(s) for s in sizes]
    if init:
        for g0 in list(init)[:cfg.pop]:
            g0 = tuple(g0)
            for d, v in enumerate(g0):
                if 0 <= v < sizes[d]:
                    tau[d][v] += cfg.init_boost

    ls = dict(calls=0, improvements=0, checks=0, infeasible=0,
              worsened=0, seconds=0.0, gain=0.0)

    def apply_ls(g: tuple) -> tuple:
        res = descend(ev, g, desc_rng)
        ls["calls"] += 1
        ls["improvements"] += res.improvements
        ls["checks"] += res.checks
        ls["infeasible"] += res.infeasible
        ls["worsened"] += res.worsened
        ls["seconds"] += res.seconds
        ls["gain"] += res.f - res.trace[0]
        # элитный муравей после LS получает феромон в своей новой позиции
        for d, v in enumerate(res.x):
            if 0 <= v < sizes[d]:
                tau[d][v] += cfg.init_boost
        return res.x

    best_f, best_g = -math.inf, None
    stall = 0
    hist = []
    t0 = time.time()

    for it in range(cfg.gens):
        # сэмплирование муравьёв по феромонам (рулетка по уровням каждого гена)
        P = []
        for _ in range(cfg.pop):
            geno = []
            for d in range(len(sizes)):
                probs = tau[d] / tau[d].sum()
                geno.append(rng.choices(range(sizes[d]), weights=probs)[0])
            P.append(tuple(geno))
        F = ev.f_many(P)

        # рекорд и стагнация
        j = int(np.argmax(F))
        if F[j] > best_f + CFG.EPS:
            best_f, best_g = float(F[j]), P[j]
            stall = 0
        else:
            stall += 1
        hist.append(best_f)

        # элитное подкрепление феромона (как в ACO ЛБ4)
        order = np.argsort(-np.asarray(F), kind="stable")
        for r in range(min(cfg.elite, len(P))):
            jj = int(order[r])
            dep = (cfg.q / (1.0 + (best_f - F[jj]) + 1e-12)) * (cfg.elite - r) / cfg.elite
            for d, v in enumerate(P[jj]):
                tau[d][v] += dep
        for d in range(len(sizes)):
            tau[d] = np.maximum(tau[d] * (1.0 - cfg.rho), cfg.tau_min)

        # триггер LS: every / stagnation (как в run_host)
        triggered = (
                (cfg.mode == "every" and (it + 1) % cfg.ls_every == 0) or
                (cfg.mode == "stagnation" and stall >= cfg.stagn_gens)
        )
        if triggered:
            Fnp = np.asarray(F, dtype=float)
            for k in np.argsort(-Fnp, kind="stable")[:cfg.ls_top]:
                P[k] = apply_ls(P[k])
                f_ls = ev.f(P[k])
                if f_ls > best_f + CFG.EPS:
                    best_f, best_g = f_ls, P[k]
            stall = 0

    if cfg.mode == "end":
        g2 = apply_ls(best_g)
        best_g, best_f = g2, ev.f(g2)
        hist[-1] = max(hist[-1], best_f)

    return dict(
        best_f=best_f, best_g=best_g, hist=np.array(hist), ls=ls, cfg=cfg,
        conv_gen=convergence_generation(hist), seconds=time.time() - t0,
        distinct_points=len(ev.touched), oracle_evals=ev.oracle.calls,
    )


#%%
# ГА-хост с встраиванием локального поиска

@dataclass
class HostCfg:
    pop: int = 60
    gens: int = 50
    pc: float = 0.9
    pm: float = 0.05
    elite_pct: float = 0.01
    tourn: int = 3
    mode: str = "none"
    descent: str = "greedy"
    ls_every: int = 5
    stagn_gens: int = 5
    ls_top: int = 1


def run_host(ev: GenoEval, cfg: HostCfg, seed: int,
             init: Optional[List[tuple]] = None) -> dict:
    rng = random.Random(f"host-{seed}")
    desc_rng = random.Random(f"ls-{seed}")
    descend = DESCENTS[cfg.descent]
    sizes = ev.genes.sizes

    P = [ev.genes.random_geno(rng) for _ in range(cfg.pop)]
    if init:
        k = min(len(init), cfg.pop)
        P[:k] = list(init)[:k]
    n_elite = max(1, math.ceil(cfg.pop * cfg.elite_pct)) if cfg.elite_pct > 0 else 0

    ls = dict(calls=0, improvements=0, checks=0, infeasible=0,
              worsened=0, seconds=0.0, gain=0.0)

    def apply_ls(g: tuple) -> tuple:
        res = descend(ev, g, desc_rng)
        ls["calls"] += 1
        ls["improvements"] += res.improvements
        ls["checks"] += res.checks
        ls["infeasible"] += res.infeasible
        ls["worsened"] += res.worsened
        ls["seconds"] += res.seconds
        ls["gain"] += res.f - res.trace[0]
        return res.x

    best_f, best_g = -math.inf, None
    stall = 0
    hist = []
    t0 = time.time()

    for gen in range(cfg.gens):
        F = np.asarray(ev.f_many(P), dtype=float)
        j = int(np.argmax(F))
        if F[j] > best_f + CFG.EPS:
            best_f, best_g = float(F[j]), P[j]
            stall = 0
        else:
            stall += 1
        hist.append(best_f)
        if gen == cfg.gens - 1:
            break

        triggered = (
                (cfg.mode == "every" and (gen + 1) % cfg.ls_every == 0) or
                (cfg.mode == "stagnation" and stall >= cfg.stagn_gens)
        )
        if triggered:
            for k in np.argsort(-F, kind="stable")[:cfg.ls_top]:
                P[k] = apply_ls(P[k])
            stall = 0

        order = np.argsort(-F, kind="stable")
        new_pop = [P[i] for i in order[:n_elite]]
        while len(new_pop) < cfg.pop:
            p1, p2 = tournament(P, F, cfg.tourn, rng), tournament(P, F, cfg.tourn, rng)
            c1, c2 = crossover(p1, p2, rng) if rng.random() < cfg.pc else (p1, p2)
            new_pop.append(mutate(c1, sizes, cfg.pm, rng))
            if len(new_pop) < cfg.pop:
                new_pop.append(mutate(c2, sizes, cfg.pm, rng))
        P = new_pop

    F = np.asarray(ev.f_many(P), dtype=float)
    j = int(np.argmax(F))
    if F[j] > best_f + CFG.EPS:
        best_f, best_g = float(F[j]), P[j]

    if cfg.mode == "end":
        g2 = apply_ls(best_g)
        best_g, best_f = g2, ev.f(g2)
        hist[-1] = max(hist[-1], best_f)

    return dict(
        best_f=best_f, best_g=best_g, hist=np.array(hist), ls=ls, cfg=cfg,
        conv_gen=convergence_generation(hist), seconds=time.time() - t0,
        distinct_points=len(ev.touched), oracle_evals=ev.oracle.calls,
    )


#%%
# Источники прироста

def source_gains(ev: GenoEval, genos: List[tuple], seed: int,
                 descents: Tuple[str, ...] = ("greedy", "stochastic", "first")) -> List[dict]:
    genos = list(genos)
    fs = ev.f_many(genos)
    g = genos[int(np.argmax(fs))]
    out = []
    for name in descents:
        res = DESCENTS[name](ev, g, random.Random(f"sg-{seed}-{name}"))
        out.append(dict(
            descent=name, start_F=res.trace[0], final_F=res.f,
            gain=res.f - res.trace[0], checks=res.checks,
            seconds=res.seconds, worsened=res.worsened,
        ))
    return out


#%%
# Функция экспериментов

def run_lab5(oracle: BatchOracle, genes: Genes, svc: Optional[OllamaStartAgent] = None,
             part: str = "both", runs: int = 10, gens: int = 100, base_seed: int = 42,
             pop: int = 15, llm_samples: int = 2,
             out_dir: str = "./lab5_out") -> Dict[str, pd.DataFrame]:

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows_a, rows_b, rows_g = [], [], []
    result = {}

    # Часть A: ACO-хост (сильнейший метод ЛБ4) со случайным стартом,
    # эксперимент встраивание LS (none/end/every/stagnation) x спуск
    # (greedy/stochastic/first)
    if part in ("A", "both"):
        for r in range(runs):
            seed = base_seed + r
            for mode, desc in CONFIGS:
                cfg = AcoHostCfg(pop=pop, gens=gens, mode=mode,
                                 descent=desc if desc != "-" else "greedy")
                ev = GenoEval(oracle, genes)
                res = run_aco_host(ev, cfg, seed)
                rows_a.append(dict(
                    seed=seed, mode=mode, descent=desc,
                    best_F=res["best_f"], conv_gen=res["conv_gen"],
                    ls_calls=res["ls"]["calls"],
                    ls_improvements=res["ls"]["improvements"],
                    ls_checks=res["ls"]["checks"],
                    ls_seconds=res["ls"]["seconds"],
                    ls_gain=res["ls"]["gain"],
                    ls_worsened=res["ls"]["worsened"],
                    ls_infeasible=res["ls"]["infeasible"],
                    seconds=res["seconds"],
                    distinct_points=res["distinct_points"],
                ))
                print(f"[lab5-A] seed={seed} {mode:10} {desc:10} "
                      f"best_F={res['best_f']:.5f} ls_gain={res['ls']['gain']:.5f} "
                      f"ls_s={res['ls']['seconds']:.2f} host=aco", flush=True)

        df_a = pd.DataFrame(rows_a)
        df_a.to_csv(out / "lab5_partA_runs.csv", index=False)
        agg_a = (df_a.groupby(["mode", "descent"], sort=False)
                 .agg(best_mean=("best_F", "mean"), best_std=("best_F", "std"),
                      best_max=("best_F", "max"),
                      conv_gen=("conv_gen", "mean"),
                      ls_improvements=("ls_improvements", "mean"),
                      ls_checks=("ls_checks", "mean"),
                      ls_seconds=("ls_seconds", "mean"),
                      ls_gain=("ls_gain", "mean"),
                      ls_worsened=("ls_worsened", "sum"),
                      ls_infeasible=("ls_infeasible", "sum"),
                      seconds=("seconds", "mean"))
                 .reset_index())
        agg_a.to_csv(out / "lab5_partA_summary.csv", index=False)
        print("\n" + agg_a.round(5).to_string(index=False))
        result["agg_a"], result["df_a"] = agg_a, df_a
        _plot(df_a, out)

    # Часть B: LLM-старт против случайного + источники прироста
    if part in ("B", "both"):
        if svc is not None and svc.use_real_llm:
            for r in range(runs):
                seed = base_seed + r
                llm_genos, st = llm_start_genos(svc, genes, n_per_gene=3,
                                                tag0=r * llm_samples)
                acc_rate = (st["llm_successes"] / st["llm_calls"]
                            if st.get("llm_calls") else float("nan"))
                for start in ("random", "llm"):
                    init = None if start == "random" else llm_genos
                    for mode, desc in CONFIGS:
                        cfg = AcoHostCfg(pop=pop, gens=gens, mode=mode,
                                         descent=desc if desc != "-" else "greedy")
                        ev = GenoEval(oracle, genes)
                        res = run_aco_host(ev, cfg, seed, init=init)
                        rows_b.append(dict(
                            seed=seed, start=start, mode=mode, descent=desc,
                            best_F=res["best_f"],
                            ls_improvements=res["ls"]["improvements"],
                            ls_checks=res["ls"]["checks"],
                            ls_gain=res["ls"]["gain"],
                            seconds=res["seconds"],
                            llm_accept_rate=acc_rate if start == "llm" else float("nan"),
                        ))
                # Источники прироста: лучшая точка LLM-старта и лучшая точка
                # ACO-хоста без уточнения (mode="none")
                aco = run_aco_host(GenoEval(oracle, genes),
                                   AcoHostCfg(pop=pop, gens=gens, mode="none"), seed)
                sources = {
                    "llm": llm_genos if llm_genos else [genes.random_geno(random.Random(seed))],
                    "classical_aco": [aco["best_g"]],
                }
                for name, gs in sources.items():
                    ev_sg = GenoEval(oracle, genes)
                    for row in source_gains(ev_sg, gs, seed):
                        rows_g.append(dict(seed=seed, source=name, **row))

            df_b = pd.DataFrame(rows_b)
            df_b.to_csv(out / "lab5_partB_runs.csv", index=False)
            agg_b = (df_b.groupby(["start", "mode", "descent"], sort=False)
                     .agg(best_mean=("best_F", "mean"), best_std=("best_F", "std"),
                          best_max=("best_F", "max"),
                          ls_improvements=("ls_improvements", "mean"),
                          ls_checks=("ls_checks", "mean"),
                          ls_gain=("ls_gain", "mean"),
                          seconds=("seconds", "mean"),
                          llm_accept_rate=("llm_accept_rate", "mean"))
                     .reset_index())
            agg_b.to_csv(out / "lab5_partB_summary.csv", index=False)
            print("\n" + agg_b.round(5).to_string(index=False))

            df_g = pd.DataFrame(rows_g)
            df_g.to_csv(out / "lab5_source_gains.csv", index=False)
            agg_g = (df_g.groupby(["source", "descent"])
                     .agg(start_F=("start_F", "mean"), final_F=("final_F", "mean"),
                          gain=("gain", "mean"), gain_std=("gain", "std"),
                          checks=("checks", "mean"), seconds=("seconds", "mean"),
                          worsened=("worsened", "sum"))
                     .reset_index())
            agg_g.to_csv(out / "lab5_source_gains_summary.csv", index=False)
            print("\nПрирост от уточнения по источникам:\n" + agg_g.round(5).to_string(index=False))

            # Журнал LLM
            if svc.llm_log:
                (out / "llm-log.jsonl").write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False, default=str)
                              for x in svc.llm_log),
                    encoding="utf-8")
                (out / "llm_stats.json").write_text(
                    json.dumps(svc.get_stats(), indent=2, ensure_ascii=False),
                    encoding="utf-8")
                print(f"\n[LLM] записано {len(svc.llm_log)} записей в llm-log.jsonl, "
                      f"статистика: {svc.get_stats()}")

            _plot_b(df_b, out)
            result["agg_b"], result["df_b"] = agg_b, df_b
            result["agg_g"], result["df_g"] = agg_g, df_g
        else:
            print("\n[lab5-B] LLM недоступна — часть B пропущена")
            result["agg_b"] = result["df_b"] = pd.DataFrame()

    print(f"\n[lab5] результаты: {out.resolve()}; "
          f"реальных вызовов оракула: {oracle.calls}")
    return result


#%%
# Графики

def _plot(df_a: pd.DataFrame, out: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[lab5] график не построен: {e}")
        return
    agg = df_a.groupby(["mode", "descent"], sort=False).agg(
        q=("best_F", "mean"), checks=("ls_checks", "mean"),
        seconds=("seconds", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    for _, r in agg.iterrows():
        ax.scatter(r.seconds, r.q, s=60)
        ax.annotate(f"{r['mode']}/{r['descent']}", (r.seconds, r.q), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("время прогона ACO, с")
    ax.set_ylabel("средний лучший F")
    ax.set_title("Качество против времени: встраивание x спуск")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "lab5_quality_vs_time.png", dpi=150, bbox_inches='tight')
    print(f"  [График] Сохранён: {out / 'lab5_quality_vs_time.png'}")
    plt.show()
    plt.close(fig)


def _plot_b(df_b: pd.DataFrame, out: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[lab5] график B не построен: {e}")
        return
    agg = df_b.groupby(["start", "mode"], sort=False).agg(
        q=("best_F", "mean"), checks=("ls_checks", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    for start in agg["start"].unique():
        sub = agg[agg["start"] == start]
        x = np.arange(len(sub))
        ax.bar(x + (0 if start == "random" else 0.2), sub["checks"], width=0.2,
               label=f"{start}: проверки соседей")
        ax.bar(x + (0.1 if start == "random" else 0.3), sub["q"] * 1000, width=0.2,
               alpha=0.6, label=f"{start}: F x1000")
    ax.set_xticks(np.arange(agg["mode"].nunique()))
    ax.set_xticklabels(agg["mode"].unique())
    ax.set_title("Часть B: стоимость LS и качество по режиму встраивания")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "lab5_partB_cost.png", dpi=150, bbox_inches='tight')
    print(f"  [График] Сохранён: {out / 'lab5_partB_cost.png'}")
    plt.show()
    plt.close(fig)