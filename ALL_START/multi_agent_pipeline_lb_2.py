from __future__ import annotations

import itertools
import requests
import json
from typing import Optional
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import simulator_body
import random
import time
from typing import List, Tuple, Dict, Any
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
#%%
# Дискретная сетка параметров
# DEFAULT_GRID = {
#     "hint_k":        [2, 8, 32, 128, 512],
#     "hint_period_s": [2.0, 30.0, 60.0],
#     "hybrid_alpha":  [0.1, 0.5, 1.0],
#     "rrf_k":         [10, 60, 200],
#     "vote_w":        [ 0.1, 0.75, 1.0],
# }

DEFAULT_GRID = {
    "hint_k":        [2, 8, 32, 128, 512],
    "hint_period_s": [2.0, 5.0, 15.0, 30.0, 60.0],
    "hybrid_alpha":  [0.1, 0.25, 0.5, 0.75, 1.0],
    "rrf_k":         [10, 60, 200],
    "vote_w":        [0.1, 0.25, 0.5, 0.75, 1.0],
}

# Пространство параметрво

SPACE = {
    "hint_k":        {"type": "int", "min": 2, "max": 512},
    "hint_period_s": {"type": "float", "min": 0.1, "max": 60.0},
    "hybrid_alpha":  {"type": "float", "min": 0.0, "max": 1.0},
    "rrf_k":         {"type": "int", "min": 10, "max": 100},
    "vote_w":        {"type": "float", "min": 0.0, "max": 1.0},
}

PROBLEM_NAME = "page-cache-ensemble"

GENE_ORDER = list(SPACE.keys())
#%%
def critic(msg):
    if not isinstance(msg, dict): return False, "not_dict", None
    for field in ["kind", "agent", "problem", "candidate", "bid"]:
        if field not in msg: return False, f"missing_{field}", None
    if msg["kind"] != "proposal" or msg["problem"] != "page-cache-ensemble": return False, "wrong_kind_problem", None
    if not (0 <= msg["bid"] <= 1): return False, "bid_out_of_range", None

    c = msg["candidate"]
    valid_c = {}
    for k, rules in SPACE.items():
        if k not in c: return False, f"missing_param_{k}", None
        val = c[k]
        if rules["type"] == "int":
            if not isinstance(val, int) or not (rules["min"] <= val <= rules["max"]):
                return False, f"invalid_{k}", None
        else:
            if not isinstance(val, (int, float)) or not (rules["min"] <= val <= rules["max"]):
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

    # Параллельный вызов для пакета конфигураций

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
# Блок алгоритмов

EPS = 1e-12

# Базовая линия: подъём по лучшему соседу до локального оптимума

def hill_climb(ev, start, iters):
    x = start
    fx = ev.f(x)
    hist, steps = [fx], 0
    while len(hist) < iters:
        nb = ev.genes.neighbors(x)
        fs = ev.f_many([n[3] for n in nb])
        i = int(np.argmax(fs))
        if fs[i] <= fx + EPS:
            break
        x, fx = nb[i][3], fs[i]
        steps += 1
        hist.append(fx)
    hist = np.array(hist + [fx] * (iters - len(hist)))
    return dict(best_f=fx, best_g=x, hist=hist, steps=steps)

# Поиск с запретами
# tenure - сколько итераций ход в обратную сторону запрещён
# Аспирация: запрещённый ход принимается, если даёт F лучше лучшего известного

def tabu_search(ev, start, iters, tenure, seed, trace=None):

    rng = random.Random(f"tabu-{seed}")
    x = start
    fx = ev.f(x)
    best_g, best_f = x, fx
    expiry = {}
    hist = np.empty(iters)
    n_forced = 0

    for it in range(iters):
        nb = ev.genes.neighbors(x)
        fs = ev.f_many([n[3] for n in nb])

        # Отбираем допустимые ходы
        top, top_f = [], -math.inf
        for i, (d, old, new, y) in enumerate(nb):
            # Проверка запрета и аспирации
            if expiry.get((d, new), -1) > it and fs[i] <= best_f + EPS:
                continue  # запрещено и не проходит аспирацию
            if fs[i] > top_f + EPS:
                top, top_f = [i], fs[i]
            elif abs(fs[i] - top_f) <= EPS:
                top.append(i)

        # Если всё запрещено - берём ход с самым ранним сроком запрета
        forced = not top
        n_forced += forced
        if forced:
            i = min(range(len(nb)),
                    key=lambda j: (expiry.get((nb[j][0], nb[j][2]), -1), -fs[j]))
        else:
            i = rng.choice(top)

        d, old, new, y = nb[i]

        if trace is not None:
            trace.append(dict(it=it, dim=d, old=old, new=new,
                              tabu=expiry.get((d, new), -1) > it,
                              f=fs[i], best_before=best_f, forced=forced))

        # Обновляем запрет: старый значение этого гена запрещено на tenure итераций
        expiry[(d, old)] = it + tenure
        x, fx = y, fs[i]
        if fx > best_f + EPS:
            best_f, best_g = fx, x
        hist[it] = best_f

    return dict(best_f=best_f, best_g=best_g, hist=hist,
                forced_share=n_forced / iters)

# Имитация отжига.
# T0 - начальная температура (в единицах среднего |delta F|)
# alpha - коэффициент охлаждения (0.95-0.99)

def simulated_annealing(ev, start, iters, T0, alpha, seed):

    rng = random.Random(f"sa-{seed}")
    sizes = ev.genes.sizes
    movable = [d for d, s in enumerate(sizes) if s > 1]

    x = start
    fx = ev.f(x)
    best_g, best_f = x, fx
    T = T0
    hist = np.empty(iters)

    for it in range(iters):
        # Выбираем случайный ген и случайное другое значение
        d = rng.choice(movable)
        v = rng.randrange(sizes[d] - 1)
        v += v >= x[d]
        y = x[:d] + (v,) + x[d + 1:]
        fy = ev.f(y)

        delta = fy - fx
        # Принимаем улучшение всегда, ухудшение - с вероятностью e^(ΔF/T)
        if delta >= 0 or (T > 1e-300 and rng.random() < math.exp(delta / T)):
            x, fx = y, fy

        if fx > best_f + EPS:
            best_f, best_g = fx, x
        hist[it] = best_f
        T *= alpha

    return dict(best_f=best_f, best_g=best_g, hist=hist)

# Средний |delta F| ненулевых ходов - единица для T0

def estimate_delta(ev, seed=0, n=200):

    rng = random.Random(f"delta-{seed}")
    ds = []
    for _ in range(n):
        g = ev.genes.random_geno(rng)
        nb = ev.genes.neighbors(g)
        d, old, new, y = rng.choice(nb)
        delta = abs(ev.f(y) - ev.f(g))
        if delta > EPS:
            ds.append(delta)
    return float(np.mean(ds)) if ds else 1.0
#%%
# Генератор стартовых точек с приоритетом Ollama
# При любой ошибке сети или отсутствии модели gracefully деградирует к random

class OllamaStartAgent:

    def __init__(self, model: str = "llama3.1:8b", url: str = "http://localhost:11434/api/generate", timeout: int = 180):
        self.model = model
        self.url = url
        self.timeout = timeout
        self.use_real_llm = self._check_ollama()

        self.stats = {
            "mode": "ollama" if self.use_real_llm else "mock_fallback",
            "llm_calls": 0,
            "llm_successes": 0,
            "llm_failures": 0,
            "fallback_to_random": 0,
            "total_points_generated": 0
        }

        if self.use_real_llm:
            print(f"[OllamaStartAgent]  Ollama доступна, использую модель: {self.model}")
        else:
            print("[OllamaStartAgent] ️ Ollama недоступна, использую заглушку/random")

    def _check_ollama(self) -> bool:
        try:
            base_url = self.url.replace("/api/generate", "")
            response = requests.get(f"{base_url}/api/tags", timeout=5)
            response.raise_for_status() # Исправлено: было raise_forStatus()
            models = [m["name"] for m in response.json().get("models", [])]
            return self.model in models
        except Exception:
            return False

    def _call_llm(self, prompt: str) -> Optional[str]:
        for attempt in range(1, 3):
            try:
                response = requests.post(
                    self.url,
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "keep_alive": -1,
                        "options": {"temperature": 0.7, "seed": 42}
                    },
                    timeout=self.timeout,
                )
                response.raise_for_status()
                return response.json().get("response", "")
            except requests.exceptions.RequestException as e:
                print(f"  [LLM] Попытка {attempt}/2 не удалась: {type(e).__name__}")
                if attempt < 2:
                    time.sleep(2 ** attempt)

        self.stats["llm_failures"] += 1
        return None

    def _build_start_prompt(self, n: int, space: Dict[str, Any]) -> str:
        prompt = "Ты — генератор стартовых точек для оптимизации параметров кэша ОС.\nПараметры:\n"
        for param, rules in space.items():
            type_desc = "целое число" if rules["type"] == "int" else "число"
            prompt += f"- {param}: {type_desc} от {rules['min']} до {rules['max']}\n"

        prompt += (
            f"\nПредложи {n} РАЗНЫХ перспективных конфигураций.\n"
            'Ответь СТРОГО JSON: {"proposals": [{"hint_period_s": 0, "hint_k": 1, "hybrid_alpha": 0.5, "rrf_k": 10, "vote_w": 0.5}, ...]}\n'
            "Важно: hint_k и rrf_k должны быть ЦЕЛЫМИ числами."
        )
        return prompt

    def _snap_to_grid(self, candidate: Dict[str, Any], genes: Any) -> Tuple[int, ...]:
        geno = []
        for param in GENE_ORDER:
            val = candidate.get(param, genes.lists[param][0])
            closest_val = min(genes.lists[param], key=lambda x: abs(x - val))
            geno.append(genes.lists[param].index(closest_val))
        return tuple(geno)

    def _parse_and_extract(self, text: str, genes: Any) -> List[Tuple[int, ...]]:
        start, end = text.find('{'), text.rfind('}') + 1
        if start < 0 or end <= start:
            return []
        try:
            data = json.loads(text[start:end])
            proposals = data.get("proposals", [])
            if not isinstance(proposals, list):
                return []

            genos = []
            for p in proposals:
                if isinstance(p, dict):
                    geno = self._snap_to_grid(p, genes)
                    if geno not in genos:
                        genos.append(geno)
            return genos
        except json.JSONDecodeError:
            return []

    def get_start_points(self, genes: Any, space: Dict[str, Any], n: int = 3, samples: int = 2, seed: int = 42) -> Tuple[List[Tuple[int, ...]], Dict]:
        valid_genos = []
        rng = random.Random(seed)

        # 1. Попытка получить точки от Ollama
        if self.use_real_llm:
            for s in range(samples):
                if len(valid_genos) >= n:
                    break

                response_text = self._call_llm(self._build_start_prompt(n, space))
                self.stats["llm_calls"] += 1

                if response_text:
                    new_genos = self._parse_and_extract(response_text, genes)
                    for g in new_genos:
                        if g not in valid_genos:
                            valid_genos.append(g)
                            self.stats["total_points_generated"] += 1
                            if len(valid_genos) >= n:
                                break
                    self.stats["llm_successes"] += 1

        # 2. Fallback: добираем случайными точками, если Ollama не справилась или её нет
        while len(valid_genos) < n:
            g = genes.random_geno(rng)
            if g not in valid_genos:
                valid_genos.append(g)
                self.stats["total_points_generated"] += 1
                self.stats["fallback_to_random"] += 1

        return valid_genos[:n], self.stats

# Отладочный генератор стартовых точек
# Не обращается к сети. Генерирует 1 "разумную" точку (середина сетки)
# и дополняет случайными для скорости отладки алгоритмов

# class OllamaStartAgent:
#
#     def __init__(self):
#         self.stats = {
#             "mode": "mock_only",
#             "llm_calls": 0,
#             "llm_successes": 0,
#             "llm_failures": 0,
#             "fallback_to_random": 0,
#             "total_points_generated": 0
#         }
#         print("[MockStartAgent] ️ Режим отладки: Ollama отключена, используется быстрая заглушка")
#
#     def get_start_points(self, genes: Any, space: Dict[str, Any], n: int = 3, samples: int = 2, seed: int = 42) -> Tuple[List[Tuple[int, ...]], Dict]:
#         valid_genos = []
#         rng = random.Random(seed)
#
#         # 1. Добавляем одну "разумную" точку по умолчанию (середины диапазонов)
#         # Это эмулирует "хороший совет" от LLM без реальных запросов
#         smart_geno = tuple(len(genes.lists[param]) // 2 for param in GENE_ORDER)
#         valid_genos.append(smart_geno)
#         self.stats["total_points_generated"] += 1
#
#         # 2. Добираем остальные точки случайным образом
#         while len(valid_genos) < n:
#             g = genes.random_geno(rng)
#             if g not in valid_genos:
#                 valid_genos.append(g)
#                 self.stats["total_points_generated"] += 1
#                 self.stats["fallback_to_random"] += 1
#
#         return valid_genos[:n], self.stats
#%%
# Списки допустимых значений каждого параметра

class Genes:

    def __init__(self, lists):
        assert set(lists.keys()) == set(GENE_ORDER)
        self.lists = {n: list(lists[n]) for n in GENE_ORDER}
        self.sizes = [len(self.lists[n]) for n in GENE_ORDER]
    # Кортеж индексов - словарь значений
    def decode(self, geno):
        return {n: self.lists[n][i] for n, i in zip(GENE_ORDER, geno)}

    def random_geno(self, rng):
        return tuple(rng.randrange(s) for s in self.sizes)

    # Окрестность: сменить один ген на любое другое допустимое значение

    def neighbors(self, geno):

        out = []
        for d, s in enumerate(self.sizes):
            for v in range(s):
                if v != geno[d]:
                    out.append((d, geno[d], v, geno[:d] + (v,) + geno[d + 1:]))
        return out

    def all_genos(self):
        return itertools.product(*[range(s) for s in self.sizes])
#%%
# Это компактное, внутреннее представление конфигурации параметров в виде кортежа целых чисел (индексов) наших геннов, признаков
# Подготовка к третьей лабораторной работе с генетическим алгоритмом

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
#%%
# Запускаем проверку алгоритмов и выводим графики

def run_lab(oracle, genes, runs=5, iters=200, base_seed=42, out_dir="./lab2_out",
             tenures=(3, 5, 10), T0_mults=(10, 100), alphas=(0.90, 0.95)):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ev = GenoEval(oracle, genes)
    dbar = estimate_delta(ev, base_seed)
    print(f"[lab2] Единица T_0 (средний |delta F| ненулевых ходов) = {dbar:.6g}")

    ollama_agent = OllamaStartAgent()

    # Стартовые точки от LLM и случайные
    llm_starts, stats = ollama_agent.get_start_points(genes, SPACE, n=runs, seed=base_seed)

    variants = (
        [("tabu", f"k={k}", dict(tenure=k)) for k in tenures] +
        [("sa", f"T0={m}x,alpha={a}", dict(T0=m * dbar, alpha=a)) for m in T0_mults for a in alphas] +
        [("hill", "steepest", {})]
    )

    rows, curves = [], {}
    modes = ("random", "llm") if stats.get("mode") != "mock_only" else ("random",)

    for mode in modes:
        for r in range(runs):
            seed = base_seed + r
            rng = random.Random(f"start-{seed}")

            if mode == "random":
                start_tabu = start_sa = genes.random_geno(rng)
            else:
                start_tabu = start_sa = llm_starts[r % len(llm_starts)]

            for algo, label, kw in variants:
                ev_run = GenoEval(oracle, genes)
                t0 = time.time()
                if algo == "tabu":
                    res = tabu_search(ev_run, start_tabu, iters, kw["tenure"], seed)
                elif algo == "sa":
                    res = simulated_annealing(ev_run, start_sa, iters, kw["T0"], kw["alpha"], seed)
                else:
                    res = hill_climb(ev_run, start_tabu, iters)
                sec = time.time() - t0

                h = res["hist"]
                rows.append(dict(
                    start=mode, algo=algo, variant=label, seed=seed,
                    best_f=res["best_f"],
                    iters_to_best=int(np.argmax(h >= res["best_f"] - EPS)) + 1,
                    distinct_points=len(ev_run.touched),
                    seconds=sec,
                    forced_share=res.get("forced_share", float("nan")),
                ))
                curves.setdefault((mode, algo, label), []).append(h)

        for algo, label, _ in variants:
            sub = [x["best_f"] for x in rows if x["start"] == mode and x["algo"] == algo and x["variant"] == label]
            if sub:
                print(f"[lab2] {mode:6} {algo:5} {label:22} mean={np.mean(sub):.5f} max={np.max(sub):.5f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "lab2_runs.csv", index=False)

    agg = (df.groupby(["start", "algo", "variant"])
           .agg(mean=("best_f", "mean"), median=("best_f", "median"),
                std=("best_f", "std"), best=("best_f", "max"),
                iters_to_best=("iters_to_best", "mean"),
                distinct_points=("distinct_points", "mean"),
                forced_share=("forced_share", "mean"),
                seconds=("seconds", "mean")).reset_index())
    agg = agg.sort_values(["start", "algo", "mean"], ascending=[True, True, False])
    agg.to_csv(out / "lab2_summary.csv", index=False)

    print("\n" + agg.round(5).to_string(index=False))
    plots(curves, agg, modes, iters)
    print(f"\n[lab2] Результаты: {out.resolve()} (oracle: реальных прогонов {oracle.calls})")
    return agg, df


def plots(curves, agg, modes, iters):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[lab2] графики не построены: {e}")
        return

    x = np.arange(1, iters + 1)
    step = max(1, iters // 200)

    for mode in modes:
        fig, ax = plt.subplots(figsize=(10, 6))
        for algo, color in (("tabu", "tab:blue"), ("sa", "tab:orange"), ("hill", "tab:green")):
            sub = agg[(agg.start == mode) & (agg.algo == algo)]
            if sub.empty:
                continue
            best_label = sub.iloc[0].variant
            key = (mode, algo, best_label)
            if key in curves:
                arr = np.array(curves[key])
                m = np.mean(arr, axis=0)
                s = np.std(arr, axis=0)
                ax.plot(x[::step], m[::step], color=color, label=f"{algo} ({best_label})")
                ax.fill_between(x[::step], m[::step] - s[::step], m[::step] + s[::step],
                                color=color, alpha=0.15)
        ax.set_xlabel("итерация")
        ax.set_ylabel("лучший F")
        ax.set_title(f"Сходимость алгоритмов (старт: {mode})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        plt.close(fig)
#%%
def main():
    print("=" * 80)
    print(" ЛАБОРАТОРНАЯ 2: METAHEURISTICS (TABU + SA)")
    print("=" * 80)

    # 1. Загрузка данных
    print("\n[1/4] Загрузка данных...")
    df = simulator_body.read_table("./data/trace_50k.csv")
    pred_log = np.load("./data/pred_50k.npy")

    args_template = SimpleNamespace(
        group_col="auto", max_events=50000, min_events=1000,
        cap_s=3600.0, warmup_frac=0.0, seed=42,
        ttl_s=3.0, t_hit_us=0.1, t_miss_us=100.0,
    )
    groups = simulator_body.build_groups(df, pred_log, args_template)
    gname = list(groups.keys())[0]
    g = groups[gname]
    cap = max(1, int(round(g["uniq"] * 0.05)))

    base_args = SimpleNamespace(seed=42, warmup_frac=0.0, ttl_s=3.0, t_hit_us=0.1, t_miss_us=100.0)
    base_hr = simulator_body.simulate_one(g, "LRU", cap, base_args)["hit_ratio"]
    print(f"  Ёмкость: {cap}, Базовый HR (LRU): {base_hr:.4f}")

    # 2. Оракул
    def eval_fn(candidate):
        K = int(max(1, min(512, round(float(candidate.get("hint_k", 32))))))
        alpha = float(max(0.0, min(1.0, candidate.get("hybrid_alpha", 0.5))))
        T = float(max(0.0, min(60.0, candidate.get("hint_period_s", 5.0))))
        rrf_k = int(max(10, min(100, round(float(candidate.get("rrf_k", 60))))))
        vote_w = float(max(0.0, min(1.0, candidate.get("vote_w", 0.5))))

        sim_args = SimpleNamespace(
            seed=42, warmup_frac=0.0, ttl_s=3.0, t_hit_us=0.1, t_miss_us=100.0,
            hint_k=K, hybrid_mode="ensemble", hybrid_alpha=alpha,
            hint_period_s=T, hint_latency_s=0.0, rrf_k=rrf_k, vote_w=vote_w,
        )
        result = simulator_body.simulate_one(g, "H-LRU", cap, sim_args)
        hr = result["hit_ratio"]
        gamma = 0.005
        cost = gamma * (0.05 / max(T, 0.05)) if T > 0 else 0.5
        F = (hr - base_hr) - cost
        return {"F": F, "hit_ratio": hr, "base_hr": base_hr, "cost": cost}

    oracle = BatchOracle(eval_fn, n_jobs=4)
    genes = Genes(DEFAULT_GRID)

    # 3. Полный прогрев пространства (оптимизация)
    print("\n[3/4] Прогрев всего пространства параметров...")
    all_configs = [genes.decode(g) for g in genes.all_genos()]

    # Сначала собираем только те, которых ещё нет в кэше
    todo = []
    for c in all_configs:
        key = tuple(sorted(c.items()))
        if key not in oracle.cache:
            todo.append(c)

    with ThreadPoolExecutor(max_workers=oracle.n_jobs) as ex:
        futures = {ex.submit(oracle.fn, c): c for c in todo}
        for future in tqdm(as_completed(futures), total=len(todo), desc="Прогрев"):
            c = futures[future]
            key = tuple(sorted(c.items()))
            oracle.cache[key] = future.result()
            oracle.calls += 1

    print(f"  Готово. Реальных вызовов симулятора: {oracle.calls}")

    # 4. Запуск экспериментов
    print("\n[4/4] Запуск экспериментов (5 прогонов × 200 итераций)...")
    agg, df = run_lab(
        oracle=oracle,
        genes=genes,
        runs=5,
        iters=200,
        base_seed=42,
        out_dir="./lab2_out",
        tenures=(3, 5, 10),
        T0_mults=(10, 100),
        alphas=(0.90, 0.95),
    )

    # Вывод результатов
    print("\n" + "=" * 80)
    print("ИТОГОВАЯ СВОДКА (agg):")
    print(agg.round(5).to_string(index=False))

    print("\n" + "=" * 80)
    print(f"Всего строк в df: {len(df)}")
    print("Первые 10 строк df:")
    print(df.head(10).to_string(index=False))

    print("\n" + "=" * 80)
    print(" ЛАБОРАТОРНАЯ 2 ЗАВЕРШЕНА")
    print("=" * 80)