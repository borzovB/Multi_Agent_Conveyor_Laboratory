# multi_agent_pipeline_lb_3.py
# Лабораторная работа №3: Модификации генетического алгоритма

from __future__ import annotations

import itertools
import requests
import json
import math
import time
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import CFG

GENE_ORDER = list(CFG.SPACE.keys())


#%%
# Критик

def critic(msg: dict) -> Tuple[bool, str, Optional[dict]]:
    if not isinstance(msg, dict):
        return False, "not_dict", None
    for field in ["kind", "agent", "problem", "candidate", "bid"]:
        if field not in msg:
            return False, f"missing_{field}", None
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
                    out.append((d, geno[d], v,
                                geno[:d] + (v,) + geno[d + 1:]))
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
        # Полный журнал LLM
        self.llm_log: List[Dict[str, Any]] = []

        if self.use_real_llm:
            print(f"[OllamaStartAgent] Ollama доступна, использую {self.model}")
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
            "Важно: hint_k и rrf_k должны быть ЦЕЛЫМИ числами."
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


def count_feasible(ev, pop, problem):
    ok = 0
    for g in pop:
        msg = {"kind": "proposal", "agent": "ga", "problem": problem,
               "candidate": ev.genes.decode(g), "bid": 0.5}
        ok += critic(msg)[0]
    return ok


def convergence_generation(best_so_far, tol=0.01):
    b = np.asarray(best_so_far)
    thr = b[-1] - tol * max(abs(b[-1]), 1e-12)
    return int(np.argmax(b >= thr)) + 1


def build_genes(source: str, seed: int, ollama_agent=None,
                n_values: int = 4, grid=None):
    if source == "grid":
        return Genes(grid), {"source": "grid", "llm_calls": 0,
                             "fallback_to_random": 0}

    lists, stats = {}, {"source": source, "llm_calls": 0,
                        "llm_successes": 0, "fallback_to_random": 0}
    rng = random.Random(f"blind-{seed}")

    for gene in GENE_ORDER:
        if source == "blind":
            s = CFG.SPACE[gene]
            vals = []
            while len(vals) < n_values:
                v = (rng.randint(s["min"], s["max"])
                     if s["type"] == "int"
                     else round(rng.uniform(s["min"], s["max"]), 3))
                if v not in vals:
                    vals.append(v)
            lists[gene] = vals
            continue

        if ollama_agent is None:
            raise ValueError("Для source='llm' нужен ollama_agent")

        vals, agent_stats = ollama_agent.get_gene_values(
            gene, n_values, CFG.SPACE)
        for k in agent_stats:
            if k in stats:
                stats[k] += agent_stats[k]

        if len(vals) < 2:
            s = CFG.SPACE[gene]
            while len(vals) < n_values:
                v = (rng.randint(s["min"], s["max"])
                     if s["type"] == "int"
                     else round(rng.uniform(s["min"], s["max"]), 3))
                if v not in vals:
                    vals.append(v)
            stats["fallback_to_random"] += (n_values - len(vals))

        lists[gene] = vals[:n_values]

    return Genes(lists), stats


def run_ga(ev, pop=60, gens=50, problem=None,
           pc=0.9, pm=0.05, elite_pct=0.01, tourn=3,
           mem_size=0, mem_frac=0.0, seed=0):
    print(f"  [GA] Запуск: pop={pop}, gens={gens}, pc={pc}, pm={pm}, "
          f"elite={elite_pct}, mem_frac={mem_frac}")

    rng = random.Random(f"ga-{seed}")
    sizes = ev.genes.sizes

    P = [ev.genes.random_geno(rng) for _ in range(pop)]
    n_elite = 0 if elite_pct <= 0 else max(1, math.ceil(pop * elite_pct))
    n_mem = math.ceil(mem_frac * pop) if (mem_size > 0 and mem_frac > 0) else 0

    memory = {}
    rec = {k: [] for k in ("best", "mean", "var", "unique", "best_so_far")}
    best_sf = -math.inf
    t0 = time.time()

    for gen in range(gens):
        F = ev.f_many(P)
        Fa = np.asarray(F)

        best_sf = max(best_sf, float(Fa.max()))
        rec["best"].append(float(Fa.max()))
        rec["mean"].append(float(Fa.mean()))
        rec["var"].append(float(Fa.var()))
        rec["unique"].append(len({ev.phenotype(g) for g in P}) / pop)
        rec["best_so_far"].append(best_sf)

        if mem_size > 0:
            for g, f in zip(P, F):
                pheno = ev.phenotype(g)
                if pheno not in memory or f > memory[pheno][0]:
                    memory[pheno] = (f, g)
            if len(memory) > mem_size:
                keep = sorted(memory.items(), key=lambda kv: -kv[1][0])[:mem_size]
                memory = dict(keep)

        if gen == gens - 1:
            break

        order = np.argsort(-Fa, kind="stable")
        new_pop = [P[i] for i in order[:n_elite]]

        target = pop - n_mem
        while len(new_pop) < target:
            p1, p2 = tournament(P, F, tourn, rng), tournament(P, F, tourn, rng)
            c1, c2 = crossover(p1, p2, rng) if rng.random() < pc else (p1, p2)
            new_pop.append(mutate(c1, sizes, pm, rng))
            if len(new_pop) < target:
                new_pop.append(mutate(c2, sizes, pm, rng))

        if n_mem and memory:
            pool = [g for _, g in memory.values()]
            new_pop.extend(rng.sample(pool, min(n_mem, len(pool))))

        while len(new_pop) < pop:
            p1, p2 = tournament(P, F, tourn, rng), tournament(P, F, tourn, rng)
            new_pop.append(mutate(crossover(p1, p2, rng)[0], sizes, pm, rng))

        P = new_pop

    return dict(
        rec={k: np.asarray(v) for k, v in rec.items()},
        final_best=best_sf,
        final_pop=P,
        feasible_final=count_feasible(ev, P, problem),
        unique_final=rec["unique"][-1],
        conv_gen=convergence_generation(rec["best_so_far"]),
        seconds=time.time() - t0,
        memory_size=len(memory),
        distinct_points=len(ev.touched),
    )


#%%
# Запуск экспериментов

def run_lab3(oracle, runs=5, gens=50, base_seed=42,
             out_dir="./lab3_out", n_values=4, pop_default=60,
             experiments=None, grid=None, problem=None,
             use_llm: bool = True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = dict(pop=pop_default, pc=0.9, pm=0.05, elite_pct=0.01,
             tourn=3, mem_size=0, mem_frac=0.0)
    exps = {
        "3B-1_population": {f"pop={p}": dict(d, pop=p)
                            for p in (30, 60, 120)},
        "3B-2_operators": {f"pm={p}_pc={c}":
                           dict(d, pm=p, pc=c)
                           for p in (0.01, 0.05, 0.15)
                           for c in (0.6, 0.9)},
        "3B-3_elitism": {f"elite={e * 100:g}%":
                         dict(d, elite_pct=e)
                         for e in (0.0, 0.01, 0.05)},
        "3B-4_memory": {f"mem_frac={m}":
                        dict(d, mem_size=20 if m else 0, mem_frac=m)
                        for m in (0.0, 0.1, 0.2)},
    }

    ollama_agent = OllamaStartAgent() if use_llm else None

    sources = ["grid", "blind", "llm"]
    exps["3B-5_gene_source"] = {
        f"source={s}": dict(d, pop=pop_default, source=s)
        for s in sources
    }

    if experiments:
        exps = {k: v for k, v in exps.items()
                if any(k.startswith(e) for e in experiments)}

    rows, curves, gstats = [], {}, []
    gcache = {}

    def get_genes_for(source, seed):
        if (source, seed) not in gcache:
            g, st = build_genes(source, seed, ollama_agent,
                                n_values, grid)
            gcache[(source, seed)] = g
            gstats.append(dict(seed=seed, **st))
        return gcache[(source, seed)]

    for exp_name, configs in exps.items():
        for cfg_name, cfg in configs.items():
            cfg = dict(cfg)
            source = cfg.pop("source", "grid")

            for r in range(runs):
                seed = base_seed + r
                genes = get_genes_for(source, seed)
                ev = GenoEval(oracle, genes)

                res = run_ga(ev, gens=gens, seed=seed,
                             problem=problem, **cfg)

                rows.append(dict(
                    experiment=exp_name, config=cfg_name,
                    source=source, seed=seed,
                    final_best=res["final_best"],
                    conv_gen=res["conv_gen"],
                    feasible_final=res["feasible_final"],
                    pop=cfg["pop"],
                    unique_final=res["unique_final"],
                    distinct_points=res["distinct_points"],
                    seconds=res["seconds"],
                ))
                curves.setdefault((exp_name, cfg_name), []).append(res["rec"])

            sub = [x["final_best"] for x in rows
                   if x["experiment"] == exp_name
                   and x["config"] == cfg_name]
            print(f"[lab3] {exp_name:18} {cfg_name:22} "
                  f"mean={np.mean(sub):.5f} max={np.max(sub):.5f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "lab3_runs.csv", index=False)

    if gstats:
        pd.DataFrame(gstats).to_csv(out / "lab3_llm_gene_stats.csv",
                                    index=False)

    agg = (df.groupby(["experiment", "config"], sort=False)
           .agg(mean=("final_best", "mean"),
                median=("final_best", "median"),
                std=("final_best", "std"),
                best=("final_best", "max"),
                conv_gen=("conv_gen", "mean"),
                feasible_final=("feasible_final", "mean"),
                unique_final=("unique_final", "mean"),
                distinct_points=("distinct_points", "mean"),
                seconds=("seconds", "mean")).reset_index())
    agg.to_csv(out / "lab3_summary.csv", index=False)

    print("\n" + agg.round(5).to_string(index=False))
    plots(curves, exps, out)

    # Сохранение журнала LLM
    if ollama_agent is not None and ollama_agent.llm_log:
        (out / "llm-log.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False, default=str)
                      for x in ollama_agent.llm_log),
            encoding="utf-8")
        print(f"\n[LLM] записано {len(ollama_agent.llm_log)} записей в "
              f"{out / 'llm-log.jsonl'}")

    print(f"\n[lab3] Результаты: {out.resolve()} "
          f"(oracle: реальных прогонов {oracle.calls})")
    return agg, df


def plots(curves, exps, out):
    for exp_name, configs in exps.items():
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
        for cfg_name in configs:
            recs = curves[(exp_name, cfg_name)]
            for ax, key, title in zip(
                    axes, ("best", "mean", "var"),
                    ("Лучшая особь поколения",
                     "Средняя по популяции",
                     "Дисперсия F (разнообразие)")):
                m = np.mean([r[key] for r in recs], axis=0)
                s = np.std([r[key] for r in recs], axis=0)
                x = np.arange(1, len(m) + 1)
                ax.plot(x, m, label=cfg_name)
                ax.fill_between(x, m - s, m + s, alpha=0.15)
                ax.set_title(title)
                ax.set_xlabel("поколение")
        axes[2].set_yscale("symlog", linthresh=1e-9)
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{exp_name}: среднее ± 1 std по прогонам")
        fig.tight_layout()

        fig.savefig(out / f"lab3_{exp_name}.png",
                    dpi=150, bbox_inches='tight')
        print(f"  [График] Сохранён: {out / f'lab3_{exp_name}.png'}")
        plt.show()
        plt.close(fig)