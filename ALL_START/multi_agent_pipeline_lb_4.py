# multi_agent_pipeline_lb_4.py
# Лабораторная работа №4: Роевые алгоритмы многомерной оптимизации

from __future__ import annotations

import math
import time
import json
import requests
from dataclasses import dataclass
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


#%%
# Тестовые функции

@dataclass
class Problem:
    dim: int
    lb: float
    ub: float
    f: object
    name: str


def sphere(x: np.ndarray) -> float:
    return float(np.sum(x ** 2))


def rastrigin(x: np.ndarray) -> float:
    return float(10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def make_test_problems(dim: int = 10) -> List[Problem]:
    return [
        Problem(dim, -5.12, 5.12, sphere, "Sphere"),
        Problem(dim, -5.12, 5.12, rastrigin, "Rastrigin"),
        Problem(dim, -5.0, 10.0, rosenbrock, "Rosenbrock"),
    ]


def selfcheck():
    d = 10
    assert abs(sphere(np.zeros(d))) < 1e-12, "Sphere(0) != 0"
    assert abs(rastrigin(np.zeros(d))) < 1e-12, "Rastrigin(0) != 0"
    assert abs(rosenbrock(np.ones(d))) < 1e-12, "Rosenbrock(1) != 0"
    print(" selfcheck: тестовые функции в минимумах равны 0")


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
            print(f"[OllamaStartAgent] Ollama доступна, модель: {self.model}")
        else:
            print("[OllamaStartAgent] Ollama недоступна, используем заглушку/random")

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
                response = requests.post(
                    self.url,
                    json={
                        "model": self.model, "prompt": prompt, "stream": False,
                        "keep_alive": -1,
                        "options": {"temperature": 0.9, "seed": 42 + step},
                    },
                    timeout=self.timeout,
                )
                response.raise_for_status()
                text = response.json().get("response", "")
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
        response = self._call_llm(prompt, step=abs(hash(gene)) % 1000)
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


def llm_start_vectors(svc: OllamaStartAgent, n: int = 10,
                      samples: int = 3, tag0: int = 0) -> Tuple[np.ndarray, Dict]:
    vecs = []
    st = dict(calls=0, proposed=0, accepted=0, rejected=0,
              failed_calls=0, reasons={})

    def _build_prompt(n_req: int, tag: int) -> str:
        sp = "\n".join(f"- {k}: {s['type']}, [{s['min']}, {s['max']}]"
                       for k, s in CFG.SPACE.items())
        return (
            "Ты — генератор стартовых точек для роевого алгоритма, "
            "который подбирает параметры гибридной политики вытеснения page cache.\n"
            f"Параметры:\n{sp}\n"
            f"Предложи {n_req} РАЗНЫХ перспективных конфигураций (вариант №{tag}).\n"
            'Ответь СТРОГО JSON: {"proposals": [{"hint_period_s": 5.0, "hint_k": 32, '
            '"hybrid_alpha": 0.5, "rrf_k": 60, "vote_w": 0.5}, ...]}\n'
            "Важно: hint_k и rrf_k должны быть ЦЕЛЫМИ числами."
        )

    for s in range(samples):
        prompt = _build_prompt(n, tag0 + s)
        response = svc._call_llm(prompt, step=tag0 + s)
        st["calls"] += 1
        if not response:
            st["failed_calls"] += 1
            continue
        start, end = response.find('{'), response.rfind('}') + 1
        if start < 0 or end <= start:
            st["rejected"] += 1
            continue
        try:
            obj = json.loads(response[start:end])
        except json.JSONDecodeError:
            st["rejected"] += 1
            continue
        props = obj.get("proposals") if isinstance(obj, dict) else None
        if not isinstance(props, list):
            st["rejected"] += 1
            continue
        for m in props[:n]:
            st["proposed"] += 1
            if not isinstance(m, dict):
                st["rejected"] += 1
                continue
            ok = True
            for k, rules in CFG.SPACE.items():
                if k not in m:
                    ok = False
                    break
                v = m[k]
                if rules["type"] == "int":
                    if not isinstance(v, int) or not (rules["min"] <= v <= rules["max"]):
                        ok = False
                        break
                else:
                    if not isinstance(v, (int, float)) or not (rules["min"] <= v <= rules["max"]):
                        ok = False
                        break
            if ok:
                vecs.append(candidate_to_vec(m))
                st["accepted"] += 1
            else:
                st["rejected"] += 1
    return (np.array(vecs) if vecs else np.zeros((0, DIM))), st

#%%
# Логарифмические границы для отображения [0,1] -> реальные диапазоны

LOG_T0, LOG_T1 = math.log(0.1), math.log(60.0)
LOG_K = math.log(512.0)
LOG_R = math.log(100.0)


def vec_to_candidate(x: np.ndarray) -> dict:
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    T = round(math.exp(LOG_T0 + x[0] * (LOG_T1 - LOG_T0)), 1)
    T = max(0.1, min(60.0, T))
    K = int(min(max(2, round(math.exp(x[1] * LOG_K))), 512))
    alpha = round(float(x[2]), 2)
    rrf = int(max(10, min(100, round(math.exp(x[3] * LOG_R)))))
    vote_w = round(float(x[4]), 2)
    return dict(
        hint_period_s=float(T), hint_k=K,
        hybrid_alpha=alpha, rrf_k=rrf, vote_w=vote_w,
    )


def candidate_to_vec(c: dict) -> np.ndarray:
    T = float(c.get("hint_period_s", 5.0))
    x0 = (math.log(max(0.1, T)) - LOG_T0) / (LOG_T1 - LOG_T0)
    x1 = math.log(max(2, min(int(c.get("hint_k", 32)), 512))) / LOG_K
    x3 = math.log(max(10, min(int(c.get("rrf_k", 60)), 100))) / LOG_R
    return np.clip(np.array([
        x0, x1, float(c.get("hybrid_alpha", 0.5)),
        x3, float(c.get("vote_w", 0.5)),
    ]), 0.0, 1.0)


class CacheVoteObjective:
    def __init__(self, oracle, base_hr: float):
        self.o = oracle
        self.base_hr = base_hr
        self.seen = set()

    def __call__(self, x: np.ndarray) -> float:
        c = vec_to_candidate(x)
        self.seen.add(tuple(sorted(c.items())))
        res = self.o.evaluate(c)
        F = float(res["F"]) if isinstance(res, dict) else float(res)
        return -F


def make_cache_problem(oracle, base_hr: float) -> Tuple[Problem, CacheVoteObjective]:
    obj = CacheVoteObjective(oracle, base_hr)
    prob = Problem(dim=DIM, lb=0.0, ub=1.0, f=obj, name="cache-vote")
    return prob, obj


#%%
# Запуск трека B

def run_track_b(oracle, base_hr: float,
                svc: Optional[OllamaStartAgent] = None,
                runs: int = 10, pop: int = 30,
                iters: int = 100,
                algos: Tuple[str, ...] = ("PSO", "ACO", "GWO", "GSA"),
                base_seed: int = 2000, n_llm: int = 10, llm_samples: int = 3,
                out_dir: str = "./lab4_out/trackB"):

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prob, obj = make_cache_problem(oracle, base_hr)
    rows = []
    modes = ["random"] + (["llm"] if svc is not None and svc.use_real_llm else [])
    for r in range(runs):
        seed = base_seed + r
        vecs, st = (llm_start_vectors(svc, n_llm, llm_samples, tag0=r * llm_samples)
                    if svc is not None and svc.use_real_llm
                    else (np.zeros((0, DIM)), {}))
        acc_rate = (st["accepted"] / st["proposed"]
                    if st.get("proposed") else float("nan"))
        for mode in modes:
            init = None if mode == "random" else vecs
            for name in algos:
                obj.seen = set()
                res = ALGORITHMS[name](prob, pop=pop, iters=iters,
                                       seed=seed, init=init).run()
                best_cc = vec_to_candidate(res["best_x"])
                rows.append(dict(
                    seed=seed, start=mode, algorithm=name,
                    best_F=-res["best_f"],
                    evals=res["evals"],
                    distinct_points=len(obj.seen),
                    seconds=res["seconds"],
                    llm_init_points=0 if init is None else len(init),
                    llm_accept_rate=acc_rate if mode == "llm" else float("nan"),
                    best_candidate=str(best_cc),
                ))
                print(f"[lab4-B] seed={seed} {mode:6} {name:4} "
                      f"best_F={-res['best_f']:.5f} distinct={len(obj.seen)}",
                      flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "lab4_trackB_runs.csv", index=False)
    agg = (df.groupby(["algorithm", "start"])
           .agg(best_mean=("best_F", "mean"), best_std=("best_F", "std"),
                best_max=("best_F", "max"),
                evals=("evals", "mean"),
                distinct_points=("distinct_points", "mean"),
                seconds=("seconds", "mean"),
                llm_accept_rate=("llm_accept_rate", "mean"))
           .reset_index())
    agg.to_csv(out / "lab4_trackB_summary.csv", index=False)
    print("\n" + agg.round(5).to_string(index=False))
    plot_track_b(df, out)
    print(f"\n[lab4-B] результаты: {out.resolve()}; "
          f"реальных вызовов оракула: {oracle.calls}")
    return df, agg


def plot_track_b(df: pd.DataFrame, out: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[lab4] график не построен: {e}")
        return

    algos = df["algorithm"].unique()
    fig, axes = plt.subplots(1, len(algos), figsize=(6 * len(algos), 4.6))

    for ax, algo in zip(np.atleast_1d(axes), algos):
        sub = df[df["algorithm"] == algo]
        data_to_plot, positions, labels = [], [], []
        for mode in ["random", "llm"]:
            m_sub = sub[sub["start"] == mode]
            if not m_sub.empty:
                data_to_plot.append(m_sub["best_F"].values)
                positions.append(1 if mode == "random" else 2)
                labels.append(mode)
        if data_to_plot:
            ax.boxplot(data_to_plot, positions=positions, widths=0.6)
            ax.set_xticks(positions)
            ax.set_xticklabels(labels)
        ax.set_title(f"{algo}: best_F по прогонам")
        ax.set_ylabel("best_F")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Трек B: random vs LLM-старт", fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / "lab4_trackB_comparison.png", dpi=150, bbox_inches='tight')
    print(f"  [График] Сохранён: {out / 'lab4_trackB_comparison.png'}")
    plt.show()
    plt.close(fig)


#%%
# Тестовые функции: запуск и графики

def ci(a: np.ndarray, z: float = 1.96) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(a, float)
    m = a.mean(0)
    h = z * a.std(0, ddof=1) / math.sqrt(len(a)) if len(a) > 1 else 0 * m
    return m, m - h, m + h


def run_tests(out_dir: str = "./lab4_out/tests",
              runs: int = None, pop: int = None,
              iters: int = None, dim: int = None,
              algos: Tuple[str, ...] = None,
              base_seed: int = None, threshold: float = None):
    """Трек A (§11.5): тестовые функции × роевые алгоритмы.
    Дефолты — из config.py (DEFAULT_*_LB4_TESTS / DEFAULT_LB4_THRESHOLD)."""
    runs = getattr(CFG, "DEFAULT_RUNS_LB4_TESTS", 30) if runs is None else runs
    pop = getattr(CFG, "DEFAULT_POP_LB4", 30) if pop is None else pop
    iters = getattr(CFG, "DEFAULT_ITERS_TESTS", 10000) if iters is None else iters
    dim = getattr(CFG, "DEFAULT_DIM_TESTS", 10) if dim is None else dim
    algos = getattr(CFG, "DEFAULT_LB4_TEST_ALGOS", ("PSO", "ACO", "GWO", "GSA")) if algos is None else tuple(algos)
    base_seed = getattr(CFG, "DEFAULT_SEEDS_LB4_TESTS", 1000) if base_seed is None else base_seed
    threshold = getattr(CFG, "DEFAULT_LB4_THRESHOLD", 1e-4) if threshold is None else threshold

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, hists = [], {}
    for prob in make_test_problems(dim):
        for name in algos:
            hs = []
            for r in range(runs):
                seed = base_seed + r
                res = ALGORITHMS[name](prob, pop=pop, iters=iters, seed=seed).run()
                rows.append(dict(
                    function=prob.name, algorithm=name, seed=seed,
                    best_f=res["best_f"], evals=res["evals"], seconds=res["seconds"],
                ))
                hs.append(res["history"])
            hists[(prob.name, name)] = np.array(hs)
            sub = [x["best_f"] for x in rows
                   if x["function"] == prob.name and x["algorithm"] == name]
            print(f"[lab4-tests] {prob.name:10} {name:4} "
                  f"mean={np.mean(sub):.3e} median={np.median(sub):.3e}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "lab4_tests_runs.csv", index=False)
    table = (df.groupby(["function", "algorithm"], sort=False)
             .agg(mean=("best_f", "mean"), median=("best_f", "median"),
                  std=("best_f", "std"),
                  share_le_thr=("best_f", lambda s: float((s <= threshold).mean())),
                  seconds=("seconds", "mean"), evals=("evals", "mean"))
             .reset_index())
    table.to_csv(out / "lab4_tests_table.csv", index=False)
    print("\n" + table.to_string(index=False))
    np.savez_compressed(out / "lab4_tests_histories.npz",
                        **{f"{f}__{a}": v for (f, a), v in hists.items()})
    _plot_tests(hists, out)
    return table, df


def _plot_tests(hists: Dict, out: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[lab4] график не построен: {e}")
        return
    funcs = sorted({f for f, _ in hists})
    fig, axes = plt.subplots(1, len(funcs), figsize=(6 * len(funcs), 4.6))
    for ax, fn in zip(np.atleast_1d(axes), funcs):
        for (f, a), h in hists.items():
            if f != fn:
                continue
            m, lo, hi = ci(h)
            x = np.arange(1, len(m) + 1) * 10
            ax.plot(x, np.maximum(m, 1e-16), label=a)
            ax.fill_between(x, np.maximum(lo, 1e-16), np.maximum(hi, 1e-16), alpha=0.15)
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xlabel("итерация")
        ax.set_ylabel("лучшее f (лог)")
        ax.set_title(f"{fn}: среднее ± 95% ДИ")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Тестовые функции: сходимость роевых алгоритмов", fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / "lab4_tests_convergence.png", dpi=150, bbox_inches='tight')
    print(f"  [График] Сохранён: {out / 'lab4_tests_convergence.png'}")
    plt.show()
    plt.close(fig)


#%%
# Оракул

class BatchOracle:
    def __init__(self, fn, n_jobs: int = 1):
        self.fn = fn
        self.cache = {}
        self.calls = 0
        self.n_jobs = n_jobs

    def evaluate(self, c: dict) -> dict:
        key = tuple(sorted(c.items()))
        if key not in self.cache:
            self.cache[key] = self.fn(c)
            self.calls += 1
        return self.cache[key]

    def save_table(self, path: str):
        rows = []
        for k, v in self.cache.items():
            row = dict(k)
            row.update(v)
            rows.append(row)
        if rows:
            pd.DataFrame(rows).to_csv(path, index=False)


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
        cost = gamma * (CFG.FRAC  / max(T, 0.05))
        F = (hr - base_hr) - cost
        return {"F": F, "hit_ratio": hr, "base_hr": base_hr, "cost": cost}
    return eval_fn


def warmup_grid(oracle: BatchOracle, genes_lists: Dict[str, List], desc: str = "grid"):
    import itertools
    all_combos = list(itertools.product(*[genes_lists[g] for g in GENE_ORDER]))
    todo = [dict(zip(GENE_ORDER, combo)) for combo in all_combos
            if tuple(sorted(dict(zip(GENE_ORDER, combo)).items())) not in oracle.cache]
    if not todo:
        print(f"  [{desc}] Все {len(all_combos)} точек уже в кэше")
        return 0
    # Полная сетка (98010 точек) при ~0.8с/вызов = ~21ч. Алгоритмы (PSO/GA/локальный
    # поиск) исследуют пространство лениво через кэш оракула; прогрев нужен лишь для
    # разнообразия стартовых точек — ограничиваем выборкой.
    max_points = getattr(CFG, "DEFAULT_LB4_WARMUP_POINTS", 400)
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
# Алгоритмы роя

class Swarm:
    name = "Swarm"

    def __init__(self, problem: Problem, pop: int = 30, iters: int = 10000,
                 seed: int = 42, init: Optional[np.ndarray] = None, every: int = 10):
        self.p = problem
        self.pop = pop
        self.iters = iters
        self.seed = seed
        self.every = every
        self.init = None if init is None else np.asarray(init, dtype=float).reshape(-1, problem.dim)
        self.rng = np.random.default_rng(seed)
        self.evals = 0

    def _f(self, X: np.ndarray) -> np.ndarray:
        self.evals += len(X)
        return np.array([self.p.f(x) for x in X], dtype=float)

    def _init_pop(self) -> np.ndarray:
        X = self.rng.uniform(self.p.lb, self.p.ub, (self.pop, self.p.dim))
        if self.init is not None and len(self.init):
            k = min(len(self.init), self.pop)
            X[:k] = np.clip(self.init[:k], self.p.lb, self.p.ub)
        return X

    def _result(self, best_x: np.ndarray, best_f: float, hist: List[float], t0: float) -> dict:
        hs = np.asarray(hist, dtype=float)
        idx = np.arange(0, len(hs), self.every)
        if len(hs) - 1 not in idx:
            idx = np.append(idx, len(hs) - 1)
        return dict(
            algorithm=self.name,
            best_x=np.array(best_x, dtype=float),
            best_f=float(best_f),
            history=hs[idx],
            evals=self.evals,
            seconds=time.time() - t0,
        )

    def run(self) -> dict:
        raise NotImplementedError


class PSO(Swarm):
    name = "PSO"

    def __init__(self, *args, c1: float = None, c2: float = None,
                 w0: float = None, w1: float = None, vmax_frac: float = None, **kwargs):
        super().__init__(*args, **kwargs)
        # Читаем параметры из CFG, если они не переданы явно (устраняем хардкод)
        self.c1 = c1 if c1 is not None else getattr(CFG, "PSO_C1", 2.0)
        self.c2 = c2 if c2 is not None else getattr(CFG, "PSO_C2", 2.0)
        self.w0 = w0 if w0 is not None else getattr(CFG, "PSO_W_START", 0.9)
        self.w1 = w1 if w1 is not None else getattr(CFG, "PSO_W_END", 0.4)
        self.vfrac = vmax_frac if vmax_frac is not None else getattr(CFG, "PSO_VMAX_FRAC", 0.2)

    def run(self) -> dict:
        t0 = time.time()
        p, d = self.p, self.p.dim
        vmax = self.vfrac * (p.ub - p.lb)
        X = self._init_pop()
        V = self.rng.uniform(-vmax, vmax, X.shape)
        F = self._f(X)
        P, PF = X.copy(), F.copy()
        j = int(np.argmin(PF))
        G, GF = P[j].copy(), PF[j]
        hist = []
        for it in range(self.iters):
            w = self.w0 - (self.w0 - self.w1) * it / max(1, self.iters - 1)
            r1 = self.rng.random((self.pop, d))
            r2 = self.rng.random((self.pop, d))
            V = w * V + self.c1 * r1 * (P - X) + self.c2 * r2 * (G - X)
            V = np.clip(V, -vmax, vmax)
            X = np.clip(X + V, p.lb, p.ub)
            F = self._f(X)
            better = F < PF
            P[better] = X[better]
            PF[better] = F[better]
            j = int(np.argmin(PF))
            if PF[j] < GF:
                G, GF = P[j].copy(), PF[j]
            hist.append(GF)
        return self._result(G, GF, hist, t0)


class ACO(Swarm):
    name = "ACO"

    def __init__(self, *args, levels: int = None, rho: float = None,
                 elite: int = 3, q: float = 1.0, tau_min: float = 1e-6,
                 init_boost: float = 5.0, **kwargs):
        super().__init__(*args, **kwargs)
        # Читаем параметры из CFG, устраняя хардкод
        self.levels = levels if levels is not None else getattr(CFG, "ACO_LEVELS", 50)
        self.rho = rho if rho is not None else getattr(CFG, "ACO_RHO", 0.1)
        self.elite = elite
        self.q = q
        self.tau_min = tau_min
        self.init_boost = init_boost

    def run(self) -> dict:
        t0 = time.time()
        p, d, K = self.p, self.p.dim, self.levels
        grid = np.linspace(p.lb, p.ub, K)
        tau = np.ones((d, K))
        cols = np.arange(d)
        if self.init is not None and len(self.init):
            for x in np.clip(self.init[:self.pop], p.lb, p.ub):
                near = np.abs(grid[None, :] - x[:, None]).argmin(axis=1)
                tau[cols, near] += self.init_boost
        best_x, best_f = None, np.inf
        hist = []
        for it in range(self.iters):
            probs = tau / tau.sum(axis=1, keepdims=True)
            cum = np.cumsum(probs, axis=1)
            u = self.rng.random((self.pop, d, 1))
            idx = np.minimum((u > cum[None]).sum(axis=2), K - 1)
            X = grid[idx]
            F = self._f(X)
            order = np.argsort(F, kind="stable")
            if F[order[0]] < best_f:
                best_f, best_x = float(F[order[0]]), X[order[0]].copy()
            tau *= (1.0 - self.rho)
            for r in range(min(self.elite, self.pop)):
                j = order[r]
                dep = self.q / (1.0 + F[j] - F[order[0]]) * (self.elite - r) / self.elite
                tau[cols, idx[j]] += dep
            tau = np.maximum(tau, self.tau_min)
            hist.append(best_f)
        return self._result(best_x, best_f, hist, t0)


class GWO(Swarm):
    name = "GWO"

    def __init__(self, *args, a0: float = None, a1: float = None, **kwargs):
        super().__init__(*args, **kwargs)
        # Читаем параметры из CFG, устраняя хардкод
        self.a0 = a0 if a0 is not None else getattr(CFG, "GWO_A_START", 2.0)
        self.a1 = a1 if a1 is not None else getattr(CFG, "GWO_A_END", 0.0)

    def run(self) -> dict:
        t0 = time.time()
        p = self.p
        if self.pop < 3:
            raise ValueError("GWO нужна популяция не меньше 3")
        X = self._init_pop()
        F = self._f(X)
        j = int(np.argmin(F))
        best_x, best_f = X[j].copy(), float(F[j])
        hist = []
        for it in range(self.iters):
            # Используем self.a0 и self.a1, прочитанные из CFG
            a = self.a0 - (self.a0 - self.a1) * it / self.iters
            order = np.argsort(F, kind="stable")
            leaders = [X[order[0]], X[order[1]], X[order[2]]]
            new = np.zeros_like(X)
            for L in leaders:
                A = 2.0 * a * self.rng.random(X.shape) - a
                C = 2.0 * self.rng.random(X.shape)
                new += L - A * np.abs(C * L - X)
            X = np.clip(new / 3.0, p.lb, p.ub)
            F = self._f(X)
            j = int(np.argmin(F))
            if F[j] < best_f:
                best_f, best_x = float(F[j]), X[j].copy()
            hist.append(best_f)
        return self._result(best_x, best_f, hist, t0)


class GSA(Swarm):
    name = "GSA"

    def __init__(self, *args, G0: float = 100.0, alpha: float = 20.0,
                 vmax_frac: float = 0.2, **kwargs):
        super().__init__(*args, **kwargs)
        self.G0, self.alpha, self.vfrac = G0, alpha, vmax_frac

    def run(self) -> dict:
        t0 = time.time()
        p = self.p
        vmax = self.vfrac * (p.ub - p.lb)
        X = self._init_pop()
        V = np.zeros_like(X)
        F = self._f(X)
        j = int(np.argmin(F))
        best_x, best_f = X[j].copy(), float(F[j])
        hist = []
        for it in range(self.iters):
            bst, wst = F.min(), F.max()
            q = (wst - F) / (wst - bst + 1e-12) + 1e-12
            M = q / q.sum()
            G = self.G0 * math.exp(-self.alpha * it / self.iters)
            k = max(1, int(round(self.pop - (self.pop - 1) * it / self.iters)))
            mask = np.zeros(self.pop)
            mask[np.argsort(F)[:k]] = 1.0
            D = X[None, :, :] - X[:, None, :]
            R = np.sqrt((D ** 2).sum(axis=2))
            coef = self.rng.random((self.pop, self.pop)) * G * (M * mask)[None, :] / (R + 1e-12)
            np.fill_diagonal(coef, 0.0)
            acc = (coef[:, :, None] * D).sum(axis=1)
            V = np.clip(self.rng.random(X.shape) * V + acc, -vmax, vmax)
            X = np.clip(X + V, p.lb, p.ub)
            F = self._f(X)
            j = int(np.argmin(F))
            if F[j] < best_f:
                best_f, best_x = float(F[j]), X[j].copy()
            hist.append(best_f)
        return self._result(best_x, best_f, hist, t0)


ALGORITHMS = {"PSO": PSO, "ACO": ACO, "GWO": GWO, "GSA": GSA}