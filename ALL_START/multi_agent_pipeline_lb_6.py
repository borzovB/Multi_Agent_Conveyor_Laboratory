# multi_agent_pipeline_lb_6.py
# Лабораторная работа №6: Мультиагентный конвейер с арбитром

from __future__ import annotations

import math
import time
import json
import random
import requests
import itertools
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import matplotlib.pyplot as plt

import simulator_body
from config import CFG

GENE_ORDER = list(CFG.SPACE.keys())
DIM = len(GENE_ORDER)
PROBLEM_NAME = CFG.PROBLEM_NAME
GENE_IDS = {g: i for i, g in enumerate(GENE_ORDER)}


#%%
# Критик

def critic(msg: dict) -> Tuple[bool, str, Optional[dict]]:
    if not isinstance(msg, dict):
        return False, "not_dict", None
    for f in ["kind", "agent", "problem", "candidate", "bid"]:
        if f not in msg:
            return False, f"missing_{f}", None
    if msg["kind"] != "proposal" or msg["problem"] != PROBLEM_NAME:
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


def canon(c: dict) -> dict:
    return {
        "hint_k": int(max(2, min(512, round(float(c.get("hint_k", 32)))))),
        "hint_period_s": float(max(0.1, min(60.0, round(float(c.get("hint_period_s", 5.0)), 1)))),
        "hybrid_alpha": float(max(0.0, min(1.0, round(float(c.get("hybrid_alpha", 0.5)), 2)))),
        "rrf_k": int(max(10, min(100, round(float(c.get("rrf_k", 60)))))),
        "vote_w": float(max(0.0, min(1.0, round(float(c.get("vote_w", 0.5)), 2)))),
    }


def snap_to_genes(c: dict, genes) -> Optional[tuple]:
    cc = canon(c)
    try:
        return tuple(genes.lists[g].index(cc[g]) for g in GENE_ORDER)
    except (ValueError, KeyError):
        return None


#%%
# Оракул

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
# Genes и GenoEval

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
# OllamaStartAgent с полным журналом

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
            print(f"[OllamaStartAgent] Ollama доступна, модель: {self.model}")
        else:
            print("[OllamaStartAgent] Ollama недоступна")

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

    def get_gene_values(self, gene: str, n_values: int,
                        space: Dict[str, Any]) -> Tuple[List[Any], Dict[str, int]]:
        rules = space[gene]
        kind = "целые числа" if rules["type"] == "int" else "вещественные числа"
        prompt = (
            f"Ты — эксперт по оптимизации параметров гибридной политики кэша ОС.\n\n"
            f"Параметр: {gene}\n"
            f"Тип: {kind}\n"
            f"Диапазон: от {rules['min']} до {rules['max']}\n\n"
            f"Предложи {n_values} РАЗНЫХ перспективных значений для этого параметра.\n"
            f'Ответь СТРОГО JSON: {{"values": [...]}}\n'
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


#%%
# Арбитр

class Arbiter:
    def __init__(self, arms, meter, start_geno, budget=CFG.DEFAULT_BUDGET_LB6, chunk=50, mode="ucb",
                 window=50, reeval=50, eps=0.1, rng=None, proto=None, run="", c=1.0):
        self.arms, self.m, self.start = arms, meter, start_geno
        self.budget, self.chunk, self.mode = budget, chunk, mode
        self.window, self.reeval, self.eps, self.c = window, reeval, eps, c
        self.rng = rng or random.Random(0)
        self.proto, self.run = proto, run
        self.steps = 0

    def _choose(self, avail):
        if self.mode == "random":
            return self.rng.choice(avail)
        if self.mode == "speed":
            if self.rng.random() < self.eps:
                return self.rng.choice(avail)
            def rate(a):
                g = sum(a.gains[-self.window:])
                e = sum(a.evals[-self.window:])
                return g / e if e > 0 else 0.0
            return max(avail, key=lambda a: (rate(a), -a.pulls))
        N = max(self.steps, 2)
        def ucb(a):
            r = a.rewards[-self.window:]
            return sum(r) / len(r) + self.c * math.sqrt(2.0 * math.log(N) / a.pulls)
        return max(avail, key=ucb)

    def run_all(self):
        t0 = time.time()
        if self.m.best_g is None:
            self.m.f(self.start)
        max_gain = 0.0
        history = []
        while self.m.used < self.budget:
            avail = [a for a in self.arms if a.available]
            if not avail:
                break
            untried = [a for a in avail if a.pulls == 0]
            arm = untried[0] if untried else self._choose(avail)
            limit = min(self.chunk, self.budget - self.m.used)
            before = self.m.best_f
            u_before = self.m.used
            self.m.cur_arm = arm.name
            stop = False
            try:
                arm.sync()
                spent = arm.step(limit)
            except BudgetStop:
                spent = self.m.used - u_before
                stop = True
            if spent == 0 and not arm.available:
                continue
            gain = max(0.0, self.m.best_f - before)
            max_gain = max(max_gain, gain)
            reward = gain / max_gain if max_gain > 0 else 0.0
            arm.pulls += 1
            arm.rewards.append(reward)
            arm.gains.append(gain)
            arm.evals.append(spent)
            arm.total_gain += gain
            arm.total_evals += spent
            self.steps += 1
            history.append(dict(step=self.steps, arm=arm.name, spent=spent, gain=gain,
                                evals_used=self.m.used, best_f=self.m.best_f))
            if stop:
                break
        return dict(history=pd.DataFrame(history), best_f=self.m.best_f,
                    best_g=self.m.best_g, used=self.m.used, distinct=self.m.distinct,
                    seconds=time.time() - t0, steps=self.steps,
                    arms={a.name: dict(pulls=a.pulls, evals=a.total_evals,
                                       gain=a.total_gain) for a in self.arms})


class Proto:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, **rec):
        self.f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


class BudgetStop(Exception):
    pass


class Meter:
    def __init__(self, ev, hard=None):
        self.ev = ev
        self.hard = hard
        self.used = 0
        self.best_f = -math.inf
        self.best_g = None
        self.cur_arm = None
        self.improvements = []

    def f_many(self, genos):
        genos = list(genos)
        if self.hard is not None and self.used + len(genos) > self.hard:
            raise BudgetStop()
        self.used += len(genos)
        vals = self.ev.f_many(genos)
        for g, v in zip(genos, vals):
            if v > self.best_f + CFG.EPS:
                self.best_f, self.best_g = float(v), g
                self.improvements.append((self.used, float(v), self.cur_arm))
        return vals

    def f(self, g):
        return self.f_many([g])[0]

    @property
    def distinct(self):
        return len(self.ev.touched)


#%%
# Агенты-источники

def estimate_delta(ev, seed=0, n=100):
    rng = random.Random(f"delta-{seed}")
    ds = []
    for _ in range(n):
        g = ev.genes.random_geno(rng)
        nb = ev.genes.neighbors(g)
        _, _, _, y = rng.choice(nb)
        delta = abs(ev.f(y) - ev.f(g))
        if delta > CFG.EPS:
            ds.append(delta)
    return float(np.mean(ds)) if ds else 1.0


def tournament(P, F, k, rng):
    idx = [rng.randrange(len(P)) for _ in range(k)]
    return P[max(idx, key=lambda i: F[i])]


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


class Arm:
    name = "arm"

    def __init__(self, meter, genes, rng):
        self.m, self.genes, self.rng = meter, genes, rng
        self.cur, self.cur_f = None, -math.inf
        self.available = True
        self.pulls = 0
        self.rewards, self.gains, self.evals = [], [], []
        self.total_gain, self.total_evals = 0.0, 0

    def random_geno(self):
        return self.genes.random_geno(self.rng)

    def kick(self, g, k=2):
        out = list(g)
        for d in self.rng.sample(range(len(g)), k):
            s = self.genes.sizes[d]
            if s > 1:
                v = self.rng.randrange(s - 1)
                out[d] = v + (v >= g[d])
        return tuple(out)

    def sync(self):
        if self.m.best_g is not None and self.m.best_f > self.cur_f + CFG.EPS:
            self.cur, self.cur_f = self.m.best_g, self.m.best_f

    def ensure_start(self):
        if self.cur is None:
            g = self.random_geno()
            self.cur, self.cur_f = g, self.m.f(g)

    def _base(self):
        return self.m.best_g if self.m.best_g is not None else self.cur

    def step(self, limit):
        raise NotImplementedError


class Greedy(Arm):
    name = "greedy"

    def step(self, limit):
        u0 = self.m.used
        self.ensure_start()
        while self.m.used - u0 < limit:
            nb = self.genes.neighbors(self.cur)
            fs = self.m.f_many([n[3] for n in nb])
            i = int(np.argmax(fs))
            if fs[i] > self.cur_f + CFG.EPS:
                self.cur, self.cur_f = nb[i][3], float(fs[i])
            else:
                self.cur = self.kick(self._base(), 2)
                self.cur_f = self.m.f(self.cur)
        return self.m.used - u0


class Tabu(Arm):
    name = "tabu"
    tenure = 10

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.expiry, self.it = {}, 0

    def step(self, limit):
        u0 = self.m.used
        self.ensure_start()
        while self.m.used - u0 < limit:
            self.it += 1
            nb = self.genes.neighbors(self.cur)
            fs = self.m.f_many([n[3] for n in nb])
            allowed = [i for i, (d, old, new, y) in enumerate(nb)
                       if self.expiry.get((d, new), -1) < self.it
                       or fs[i] > self.m.best_f + CFG.EPS]
            pool = allowed or list(range(len(nb)))
            i = max(pool, key=lambda j: (fs[j], -j))
            d, old, new, y = nb[i]
            self.expiry[(d, old)] = self.it + self.tenure
            self.cur, self.cur_f = y, float(fs[i])
        return self.m.used - u0


class Anneal(Arm):
    name = "anneal"

    def __init__(self, *a, T0=1e-3, alpha=0.995, **kw):
        super().__init__(*a, **kw)
        self.T, self.alpha = T0, alpha

    def step(self, limit):
        u0 = self.m.used
        self.ensure_start()
        sizes = self.genes.sizes
        movable = [d for d, s in enumerate(sizes) if s > 1]
        while self.m.used - u0 < limit:
            d = self.rng.choice(movable)
            v = self.rng.randrange(sizes[d] - 1)
            v += v >= self.cur[d]
            y = self.cur[:d] + (v,) + self.cur[d + 1:]
            fy = self.m.f(y)
            delta = fy - self.cur_f
            if delta >= 0 or self.rng.random() < math.exp(delta / max(self.T, 1e-300)):
                self.cur, self.cur_f = y, fy
            self.T = max(self.T * self.alpha, 1e-12)
        return self.m.used - u0


class GA(Arm):
    name = "ga"
    pop_size = 30
    pm = 0.05

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.P = None

    def sync(self):
        pass

    def step(self, limit):
        u0 = self.m.used
        if self.P is None:
            self.P = [self.random_geno() for _ in range(self.pop_size)]
        while self.m.used - u0 < limit:
            F = np.asarray(self.m.f_many(self.P), dtype=float)
            j = int(np.argmax(F))
            self.cur, self.cur_f = self.P[j], float(F[j])
            if self.m.best_g is not None:
                self.P[int(np.argmin(F))] = self.m.best_g
            new = [self.P[j]]
            while len(new) < self.pop_size:
                p1 = tournament(self.P, F, 3, self.rng)
                p2 = tournament(self.P, F, 3, self.rng)
                c1, _ = crossover(p1, p2, self.rng)
                new.append(mutate(c1, self.genes.sizes, self.pm, self.rng))
            self.P = new
        return self.m.used - u0


class LocalSearch(Arm):
    name = "local"

    def step(self, limit):
        u0 = self.m.used
        self.ensure_start()
        while self.m.used - u0 < limit:
            nb = self.genes.neighbors(self.cur)
            order = list(range(len(nb)))
            self.rng.shuffle(order)
            moved = False
            for j in order:
                if self.m.used - u0 >= limit:
                    break
                y = nb[j][3]
                fy = self.m.f(y)
                if fy > self.cur_f + CFG.EPS:
                    self.cur, self.cur_f = y, fy
                    moved = True
                    break
            if not moved:
                if self.m.used - u0 >= limit:
                    break
                self.cur = self.kick(self._base(), 2)
                self.cur_f = self.m.f(self.cur)
        return self.m.used - u0


class LLMArm(Arm):
    name = "llm-gen-1"

    def __init__(self, meter, genes, rng, svc, run, proto, max_calls=10, n=5):
        super().__init__(meter, genes, rng)
        self.svc, self.run, self.proto = svc, run, proto
        self.max_calls, self.n, self.calls = max_calls, n, 0

    def step(self, limit):
        u0 = self.m.used
        if self.calls >= self.max_calls:
            self.available = False
            return 0
        self.calls += 1
        prompt = (
            "Ты — генератор стартовых точек для оптимизации параметров кэша ОС.\n"
            "Параметры:\n"
            "- hint_k: целое число от 2 до 512\n"
            "- hint_period_s: число от 0.1 до 60.0\n"
            "- hybrid_alpha: число от 0.0 до 1.0\n"
            "- rrf_k: целое число от 10 до 100\n"
            "- vote_w: число от 0.0 до 1.0\n"
            f"\nПредложи {self.n} РАЗНЫХ перспективных конфигураций.\n"
            'Ответь СТРОГО JSON: {"proposals": [{"hint_period_s": 5.0, "hint_k": 32, '
            '"hybrid_alpha": 0.5, "rrf_k": 60, "vote_w": 0.5}, ...]}\n'
            "Важно: hint_k и rrf_k должны быть ЦЕЛЫМИ числами."
        )
        try:
            resp = self.svc._call_llm(prompt, step=self.calls)
        except Exception as e:
            self.proto(run=self.run, kind="reject", agent=self.name,
                       reason=f"llm_error: {e!r}")
            return 0
        if not resp:
            self.proto(run=self.run, kind="reject", agent=self.name,
                       reason="no_response")
            return 0
        start, end = resp.find('{'), resp.rfind('}') + 1
        if start < 0 or end <= start:
            self.proto(run=self.run, kind="reject", agent=self.name, reason="no_json")
            return 0
        try:
            obj = json.loads(resp[start:end])
        except json.JSONDecodeError:
            self.proto(run=self.run, kind="reject", agent=self.name, reason="json_error")
            return 0
        props = obj.get("proposals") if isinstance(obj, dict) else None
        if not isinstance(props, list):
            self.proto(run=self.run, kind="reject", agent=self.name,
                       reason="not_proposals")
            return 0

        genos, acc = [], 0
        for msg in props[:self.n]:
            msg_with_bid = {
                "kind": "proposal", "agent": self.name, "problem": PROBLEM_NAME,
                "candidate": msg if isinstance(msg, dict) else {}, "bid": 0.5,
            }
            ok, reason, cc = critic(msg_with_bid)
            if not ok:
                self.proto(run=self.run, kind="reject", agent=self.name, reason=reason)
                continue
            g = snap_to_genes(cc, self.genes)
            if g is not None:
                genos.append(g)
                acc += 1
                self.proto(run=self.run, kind="proposal", agent=self.name,
                           candidate=self.genes.decode(g))
        genos = list(dict.fromkeys(genos))
        if genos:
            vals = self.m.f_many(genos)
            for g, v in zip(genos, vals):
                self.proto(run=self.run, kind="score", agent=self.name, score=float(v),
                           candidate=self.genes.decode(g))
        return self.m.used - u0


#%%
# Конвейеры и запуск

def _classical(meter, genes, seed, T0):
    return [Greedy(meter, genes, random.Random(f"greedy-{seed}")),
            Tabu(meter, genes, random.Random(f"tabu-{seed}")),
            Anneal(meter, genes, random.Random(f"anneal-{seed}"), T0=T0),
            GA(meter, genes, random.Random(f"ga-{seed}")),
            LocalSearch(meter, genes, random.Random(f"local-{seed}"))]


def run_pipeline(name, oracle, genes, seed, T0, svc=None, proto=None, mode="ucb",
                 budget=500, chunk=50, llm_max_calls=10, classical_only=False, only=None):
    run = f"{name}-s{seed}"
    meter = Meter(GenoEval(oracle, genes), hard=budget)
    start = genes.random_geno(random.Random(f"start-{seed}"))
    arms = _classical(meter, genes, seed, T0)
    if svc is not None and svc.use_real_llm and not classical_only:
        arms.append(LLMArm(meter, genes, random.Random(f"llm-{run}"), svc, run,
                           proto or (lambda **k: None), max_calls=llm_max_calls))
    if only is not None:
        arms = [a for a in arms if a.name == only]
    if name == "llm_only":
        arms = [a for a in arms if a.name == "llm-gen-1"]
    arb = Arbiter(arms, meter, start, budget=budget, chunk=chunk, mode=mode,
                  rng=random.Random(f"arb-{run}"), proto=proto, run=run)
    res = arb.run_all()
    res.update(pipeline=name, seed=seed)
    res["best_candidate"] = canon(genes.decode(res["best_g"])) \
        if res["best_g"] is not None else None
    return res


def run_lab6(oracle, genes, svc=None, seeds=(42, 43), budget=500, chunk=50,
             llm_max_calls=10, out_dir="./lab6_out"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    proto = Proto(out / "protocol.jsonl")
    summary_rows, sel_rows = [], []

    pipelines = [
        ("conveyor_ucb", dict(mode="ucb")),
        ("conveyor_speed", dict(mode="speed")),
        ("classical_ucb", dict(mode="ucb", classical_only=True)),
        ("classical_random", dict(mode="random", classical_only=True)),
    ]
    if svc is not None and svc.use_real_llm:
        pipelines.append(("llm_only", dict(mode="random")))
    pipelines += [(f"single_{n}", dict(mode="random", classical_only=True, only=n))
                  for n in ["greedy", "tabu", "anneal", "ga", "local"]]

    for seed in seeds:
        T0 = max(estimate_delta(GenoEval(oracle, genes), seed), 1e-6)
        for name, kw in pipelines:
            res = run_pipeline(name, oracle, genes, seed, T0, svc=svc, proto=proto,
                               budget=budget, chunk=chunk,
                               llm_max_calls=llm_max_calls, **kw)
            row = dict(pipeline=name, seed=seed, best_F=res["best_f"],
                       evals_used=res["used"], distinct_points=res["distinct"],
                       steps=res["steps"], seconds=res["seconds"],
                       best_candidate=str(res["best_candidate"]))
            for an, st in res["arms"].items():
                row[f"evals_{an}"] = st["evals"]
                row[f"gain_{an}"] = st["gain"]
                row[f"pulls_{an}"] = st["pulls"]
            summary_rows.append(row)
            h = res["history"]
            if len(h):
                sel_rows.append(h.assign(pipeline=name, seed=seed))
            print(f"[lab6] seed={seed} {name:18} best_F={res['best_f']:.5f} "
                  f"evals={res['used']} distinct={res['distinct']} steps={res['steps']}",
                  flush=True)
    proto.close()

    runs = pd.DataFrame(summary_rows)
    runs.to_csv(out / "lab6_runs.csv", index=False)
    if sel_rows:
        pd.concat(sel_rows, ignore_index=True).to_csv(out / "lab6_selections.csv",
                                                      index=False)

    agg = (runs.groupby("pipeline", sort=False)
           .agg(best_mean=("best_F", "mean"), best_std=("best_F", "std"),
                best_max=("best_F", "max"),
                evals_used=("evals_used", "mean"),
                distinct_points=("distinct_points", "mean"),
                seconds=("seconds", "mean"))
           .reset_index())
    agg.to_csv(out / "lab6_summary.csv", index=False)
    print("\n" + agg.round(5).to_string(index=False))

    _plots(out, sel_rows, seeds)

    # Журнал LLM
    if svc is not None and svc.llm_log:
        (out / "llm-log.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False, default=str)
                      for x in svc.llm_log),
            encoding="utf-8")
        (out / "llm_stats.json").write_text(
            json.dumps(svc.get_stats(), indent=2, ensure_ascii=False),
            encoding="utf-8")
        print(f"\n[LLM] записано {len(svc.llm_log)} записей в llm-log.jsonl, "
              f"статистика: {svc.get_stats()}")

    print(f"\n[lab6] результаты: {out.resolve()}; протокол: protocol.jsonl; "
          f"реальных вызовов оракула: {oracle.calls}")
    return agg, runs


def _plots(out, sel_rows, seeds):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[lab6] график не построен: {e}")
        return
    if sel_rows:
        h = pd.concat(sel_rows, ignore_index=True)
        h = h[(h.pipeline == "conveyor_ucb") & (h.seed == seeds[0])]
        if len(h):
            names = sorted(h.arm.unique())
            color = {n: i for i, n in enumerate(names)}
            fig, ax = plt.subplots(figsize=(11, 3.8))
            ax.scatter(h.step, [color[a] for a in h.arm],
                       c=[color[a] for a in h.arm],
                       cmap="tab10", s=18, vmin=0, vmax=max(9, len(names) - 1))
            ax.set_yticks(list(color.values()))
            ax.set_yticklabels(list(color.keys()))
            ax.set_xlabel("шаг арбитра (chunk оценок)")
            ax.set_title(f"Какой агент выбран по ходу решения (UCB, seed={seeds[0]})")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out / "lab6_selection.png", dpi=150, bbox_inches='tight')
            print(f"  [График] Сохранён: {out / 'lab6_selection.png'}")
            plt.show()
            plt.close(fig)