# multi_agent_pipeline_lb_3.py — ЛБ3: генетический алгоритм на общей сетке/оракуле
# Согласован с ЛБ1 и ЛБ2: общий оракул (common_objective), общий критик (lb_1),
# общая сетка (co.GRID), общие данные (co.load_splits), единый формат LLM-журнала.
from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt

import matplotlib

from config import CFG
import common_objective as co

# Общий критик импортируется из ЛБ1 (как в ЛБ2) — единый контракт для всех лаб.
try:
    from multi_agent_pipeline_lb_1 import critic as _critic
except ImportError:
    _critic = None
    print("[!] Не удалось импортировать critic из lb_1 — используется встроенная проверка")

GENE_ORDER = list(CFG.SPACE.keys())
EPS = 1e-12


class BudgetExhausted(Exception):
    """Бюджет уникальных оценок на прогон исчерпан — корректная остановка ГА."""
    pass


# ---------------------------------------------------------------------------
# Генотипы: индексы в (возможно урезанной) сетке. Декодирование → dict параметров.
# Оракул (co.make_objective) сам делает co.snap, поэтому значения всегда на сетке.
# ---------------------------------------------------------------------------

class Genes:
    def __init__(self, lists: Dict[str, list]):
        assert set(lists.keys()) == set(GENE_ORDER), \
            f"ожидались гены {GENE_ORDER}, получили {list(lists.keys())}"
        self.lists = {n: list(lists[n]) for n in GENE_ORDER}
        self.sizes = [len(self.lists[n]) for n in GENE_ORDER]

    def decode(self, geno) -> dict:
        return {n: self.lists[n][i] for n, i in zip(GENE_ORDER, geno)}

    def random_geno(self, rng: random.Random) -> tuple:
        return tuple(rng.randrange(s) for s in self.sizes)

    def n_points(self) -> int:
        n = 1
        for s in self.sizes:
            n *= s
        return n


# ---------------------------------------------------------------------------
# Оценка с бюджетом уникальных точек на прогон (как GenoEval в ЛБ2).
# Реальная симуляция идёт через co.make_objective → общий кэш _MEMO.
# ev.touched — уникальные фенотипы, попробованные в ЭТОМ прогоне ГА.
# ---------------------------------------------------------------------------

class GenoEval:
    def __init__(self, fn, genes: Genes, budget: int):
        self.fn = fn
        self.genes = genes
        self.budget = budget
        self.gcache: Dict[tuple, float] = {}
        self.touched: set = set()
        self.best_f = -math.inf
        self.best_g: Optional[tuple] = None

    def _eval_one(self, g) -> float:
        if g not in self.gcache:
            if len(self.touched) >= self.budget:
                raise BudgetExhausted
            c = self.genes.decode(g)
            res = self.fn(c)                       # общий оракул (с _MEMO)
            self.gcache[g] = float(res["F"])
            self.touched.add(tuple(sorted(c.items())))
            if self.gcache[g] > self.best_f:
                self.best_f, self.best_g = self.gcache[g], g
        return self.gcache[g]

    def f_many(self, genos) -> List[float]:
        out = []
        for g in genos:
            out.append(self._eval_one(g))
        return out

    def phenotype(self, g) -> tuple:
        return tuple(sorted(self.genes.decode(g).items()))


# ---------------------------------------------------------------------------
# Операторы ГА
# ---------------------------------------------------------------------------

def crossover(p1, p2, rng: random.Random):
    cut = rng.randrange(1, len(p1))
    return p1[:cut] + p2[cut:], p2[:cut] + p1[cut:]


def mutate(g, sizes, pm, rng: random.Random):
    out = list(g)
    for d, s in enumerate(sizes):
        if s > 1 and rng.random() < pm:
            v = rng.randrange(s - 1)
            out[d] = v + (v >= g[d])
    return tuple(out)


def tournament(P, F, k, rng: random.Random):
    idx = [rng.randrange(len(P)) for _ in range(k)]
    return P[max(idx, key=lambda i: F[i])]


def count_feasible(ev: GenoEval, pop, problem: str) -> int:
    """Сколько особей в популяции проходят критик (контракт §17.3.1)."""
    if _critic is None:
        return len(pop)
    ok = 0
    for g in pop:
        msg = {"kind": "proposal", "agent": "ga", "problem": problem,
               "candidate": ev.genes.decode(g), "bid": 0.5}
        ok += int(_critic(msg)[0])
    return ok


def convergence_generation(best_so_far: List[float], tol: float = 0.01) -> int:
    """Поколение, после которого best_so_far перестаёт расти заметно."""
    b = np.asarray(best_so_far, dtype=float)
    if len(b) == 0:
        return 0
    thr = b[-1] - tol * max(abs(b[-1]), 1e-12)
    return int(np.argmax(b >= thr)) + 1


# ---------------------------------------------------------------------------
# LLM-агент для генерации значений генов (эксперимент 3B-5).
# Журнал в том же формате, что в ЛБ1/ЛБ2: ts/model/step/prompt/response/accepted/reason.
# ---------------------------------------------------------------------------

class LLMGeneAgent:
    def __init__(self, seed: int = 42, strict: bool = True):
        self.seed = int(seed)
        self.url = CFG.OLLAMA_URL
        self.model = CFG.OLLAMA_MODEL
        self.timeout = CFG.OLLAMA_TIMEOUT
        self.degraded = False
        self.log: List[Dict[str, Any]] = []
        self.real_calls = 0
        self.errors = 0

        if not self._check():
            if strict:
                raise RuntimeError(f"Ollama или модель {self.model} недоступны. Запустить Ollama.")
            self.degraded = True
            self.log.append({
                "ts": _ts(), "model": self.model, "step": 0, "prompt": None,
                "response": None, "accepted": False,
                "reason": "ollama_unavailable_at_init",
            })
            print(f"[LLMGeneAgent] Ollama недоступна → режим деградации")
            return
        print(f"[LLMGeneAgent] Ollama доступна, использую {self.model}")

    def _check(self) -> bool:
        try:
            base = self.url.replace("/api/generate", "")
            r = requests.get(f"{base}/api/tags", timeout=5)
            r.raise_for_status()
            return self.model in [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return False

    def _ask(self, prompt: str, step: int) -> Optional[str]:
        rec = {"ts": _ts(), "model": self.model, "step": step, "prompt": prompt,
               "response": None, "accepted": None, "reason": "pending"}
        self.log.append(rec)
        last_err: Optional[Exception] = None
        for attempt in (1, 2):
            try:
                r = requests.post(self.url, json={
                    "model": self.model, "prompt": prompt, "stream": False,
                    "keep_alive": -1,
                    "options": {"temperature": 0.9, "seed": self.seed * 1000 + step},
                }, timeout=self.timeout)
                r.raise_for_status()
                rec["response"] = r.json().get("response", "")
                return rec["response"]
            except requests.exceptions.RequestException as e:
                last_err = e
                if attempt == 1:
                    time.sleep(2)
        self.errors += 1
        rec.update(accepted=False, reason=f"request_error: {type(last_err).__name__}")
        return None

    def _build_prompt(self, gene: str, n: int) -> str:
        rules = CFG.SPACE[gene]
        kind = "целое число" if rules["type"] == "int" else "число"
        span = rules["max"] - rules["min"]
        lines = [
            "Ты — генератор значений параметров гибридной политики кэша страниц ОС.",
            f"Сейчас работаем ТОЛЬКО с параметром '{gene}'.",
            f"Диапазон: от {rules['min']} до {rules['max']} ({kind}), ширина диапазона {span}.",
            f"Предложи {n} РАЗНЫХ перспективных значений для '{gene}'.",
            "ВАЖНО — диверсификатор: значения должны быть РАЗБРОСАНЫ по всему диапазону,",
            "а не кучковаться в одной зоне. Минимум одно значение должно отличаться от",
            f"остальных не менее чем на 30% ширины диапазона ({0.3*span:.3g}).",
            "Цель — исследовать разные зоны пространства, а не уточнять одну.",
            'Ответь СТРОГО JSON (без markdown): {"values": [<v1>, <v2>, ...]}',
            f"Все значения должны быть {kind} и лежать в указанном диапазоне.",
        ]
        return "\n".join(lines) + "\n"

    def _parse(self, text: str, gene: str, n: int) -> List[Any]:
        s, e = text.find("{"), text.rfind("}") + 1
        if s < 0 or e <= s:
            return []
        try:
            data = json.loads(text[s:e])
        except json.JSONDecodeError:
            return []
        vals = data.get("values", []) if isinstance(data, dict) else []
        if not isinstance(vals, list):
            return []
        rules = CFG.SPACE[gene]
        out: List[Any] = []
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if not (rules["min"] <= v <= rules["max"]):
                continue
            v = int(round(v)) if rules["type"] == "int" else round(float(v), 3)
            if v not in out:
                out.append(v)
        return out[:n]

    def get_gene_values(self, gene: str, n: int) -> Tuple[List[Any], Dict[str, int]]:
        if self.degraded:
            return [], {"llm_calls": 0, "accepted": 0, "rejected": 0}
        step = abs(hash(gene)) % 1000
        text = self._ask(self._build_prompt(gene, n), step)
        if text is None:
            return [], {"llm_calls": 1, "accepted": 0, "rejected": 0}
        vals = self._parse(text, gene, n)
        self.real_calls += 1
        if self.log:
            self.log[-1].update(accepted=bool(vals),
                                reason="ok" if vals else "no_valid_values")
        return vals, {"llm_calls": 1, "accepted": len(vals),
                      "rejected": n - len(vals)}

    def get_stats(self) -> dict:
        return {
            "real_calls": self.real_calls,
            "errors": self.errors,
            "log_entries": len(self.log),
            "accepted": sum(r.get("accepted") is True for r in self.log),
            "rejected": sum(r.get("accepted") is False for r in self.log),
        }


def _ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# Построение генов из трёх источников для эксперимента 3B-5.
# grid  — полная общая сетка co.GRID;
# blind — n_values случайных значений на сетке на ген;
# llm   — n_values значений от LLM (с привязкой к сетке через co.snap).
# ---------------------------------------------------------------------------

def build_genes(source: str, seed: int, llm_agent: Optional[LLMGeneAgent] = None,
                n_values: int = 3, grid: Optional[dict] = None) -> Tuple[Genes, dict]:
    """
    Построение генотипов из трёх источников для эксперимента 3B-5.

    Источники:
      - grid  : полная общая сетка co.GRID (все значения параметров)
      - blind : n_values случайных значений на ген из сетки
      - llm   : n_values значений от LLM + принудительное добавление краёв сетки

    КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: для source='llm' гарантированно добавляем min и max
    из полной сетки, иначе LLM может пропустить критические экстремальные значения
    (например, hint_period_s=0.1, которое оказалось ключевым для хорошего результата).

    Возвращает:
      (Genes, stats) — объект генов и статистику построения
    """
    grid = grid or co.GRID

    # --- Источник 1: полная сетка (без модификаций) ---
    if source == "grid":
        return Genes(grid), {
            "source": "grid",
            "llm_calls": 0,
            "llm_accepted": 0,
            "fallback_to_random": 0,
            "edge_values_added": 0,
        }

    rng = random.Random(f"genes-{source}-{seed}")
    lists: Dict[str, list] = {}
    stats = {
        "source": source,
        "llm_calls": 0,
        "llm_accepted": 0,
        "fallback_to_random": 0,
        "edge_values_added": 0,
    }

    for gene in GENE_ORDER:
        rules = CFG.SPACE[gene]
        grid_vals = sorted(grid[gene])

        # --- Источник 2: случайные значения из сетки ---
        if source == "blind":
            k = min(n_values, len(grid_vals))
            vals = list(rng.sample(grid_vals, k))

        # --- Источник 3: значения от LLM + края сетки ---
        elif source == "llm":
            if llm_agent is None:
                raise ValueError("source='llm' требует llm_agent")

            # 1. Получаем сырые значения от LLM
            raw, astats = llm_agent.get_gene_values(gene, n_values)
            stats["llm_calls"] += astats.get("llm_calls", 0)
            stats["llm_accepted"] += astats.get("accepted", 0)

            # 2. Привязываем к общей сетке (snap)
            vals: List[Any] = []
            for v in raw:
                snapped = min(grid_vals, key=lambda x: abs(x - v))
                snapped = int(snapped) if rules["type"] == "int" else float(snapped)
                if snapped not in vals:
                    vals.append(snapped)

            # 3. КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: гарантированно добавляем края сетки
            #    Это защищает от ситуации, когда LLM не предложила критическое
            #    экстремальное значение (например, hint_period_s=0.1).
            edges_added_for_gene = 0
            for edge in (grid_vals[0], grid_vals[-1]):  # min и max из полной сетки
                if edge not in vals:
                    vals.insert(0, edge)  # в начало — чтобы иметь приоритет
                    edges_added_for_gene += 1
            stats["edge_values_added"] += edges_added_for_gene

            # 4. Fallback: если всё ещё мало значений — добираем случайными
            if len(vals) < 2:
                for v in grid_vals:
                    if v not in vals:
                        vals.append(v)
                        stats["fallback_to_random"] += 1
                    if len(vals) >= n_values:
                        break

            # 5. Обрезаем до n_values (края имеют приоритет, т.к. в начале списка)
            vals = vals[:n_values]

        else:
            raise ValueError(f"неизвестный source: {source}")

        lists[gene] = vals

    return Genes(lists), stats


# ---------------------------------------------------------------------------
# Генетический алгоритм
# ---------------------------------------------------------------------------

def run_ga(ev: GenoEval, genes: Genes, pop: int, gens: int,
           pc: float, pm: float, elite_pct: float, tourn: int,
           mem_size: int, mem_frac: float, seed: int,
           problem: str,
           stall_patience: int = 8, restart_frac: float = 0.30,
           diversity_floor: float = 0.15, pm_boost: float = 3.0,
           max_stall_restarts: int = 3) -> dict:
    """ГА с защитой от преждевременной сходимости.

    Механизмы:
      • stall detection: если best_so_far не растёт stall_patience поколений →
        пересев restart_frac·pop случайных индивидов + временный множитель pm_boost на pm;
      • diversity floor: если unique/pop < diversity_floor → принудительная мутация всей популяции;
      • early stop: после max_stall_restarts рестартов без улучшения — остановка (сходится).
    """
    rng = random.Random(f"ga-{seed}")
    sizes = genes.sizes

    P = [genes.random_geno(rng) for _ in range(pop)]
    n_elite = max(0, math.ceil(pop * elite_pct)) if elite_pct > 0 else 0
    n_mem = math.ceil(mem_frac * pop) if (mem_size > 0 and mem_frac > 0) else 0

    memory: Dict[tuple, Tuple[float, tuple]] = {}
    rec = {k: [] for k in ("best", "mean", "var", "unique", "best_so_far",
                            "stall_restarts", "pm_effective")}
    best_sf = -math.inf
    last_improve_gen = -1
    stall_restarts = 0
    pm_eff = pm
    t0 = time.time()
    stopped = False

    for gen in range(gens):
        try:
            F = ev.f_many(P)
        except BudgetExhausted:
            stopped = True
            break
        Fa = np.asarray(F, dtype=float)
        prev_best = best_sf
        best_sf = max(best_sf, float(Fa.max()))
        if best_sf > prev_best + EPS:
            last_improve_gen = gen
        stall = gen - last_improve_gen

        rec["best"].append(float(Fa.max()))
        rec["mean"].append(float(Fa.mean()))
        rec["var"].append(float(Fa.var()))
        uniq = len({ev.phenotype(g) for g in P}) / pop
        rec["unique"].append(uniq)
        rec["best_so_far"].append(best_sf)
        rec["stall_restarts"].append(stall_restarts)
        rec["pm_effective"].append(pm_eff)

        # память (меметика)
        if mem_size > 0:
            for g, f in zip(P, F):
                ph = ev.phenotype(g)
                if ph not in memory or f > memory[ph][0]:
                    memory[ph] = (f, g)
            if len(memory) > mem_size:
                keep = sorted(memory.items(), key=lambda kv: -kv[1][0])[:mem_size]
                memory = dict(keep)

        if gen == gens - 1:
            break

        # --- АНТИ-ВЫРОЖДЕНИЕ -------------------------------------------------
        # 1) diversity floor: популяция почти однородна → принудительная мутация
        if uniq < diversity_floor:
            pm_eff = min(pm * pm_boost, 0.5)
        else:
            pm_eff = pm

        # 2) stall → рестарт restart_frac·pop случайными + временный буст pm
        if stall >= stall_patience:
            stall_restarts += 1
            if stall_restarts > max_stall_restarts:
                # исчерпаны рестарты → признаём сходимость, выходим досрочно
                break
            n_reseed = max(1, int(restart_frac * pop))
            # сохраняем элиту, остальное — свежая случайная кровь
            order = np.argsort(-Fa, kind="stable")
            keep_idxs = list(order[:max(n_elite, 1)])
            new_pop = [P[i] for i in keep_idxs]
            # пересев случайными (не из памяти — чтобы разорвать аттрактор)
            while len(new_pop) < pop - n_reseed:
                new_pop.append(genes.random_geno(rng))
            # ещё n_reseed потомков элиты с сильной мутацией (диверсификация вокруг лучшего)
            elite_g = P[int(order[0])]
            strong_pm = min(pm * pm_boost * 2, 0.6)
            for _ in range(n_reseed):
                new_pop.append(mutate(elite_g, sizes, strong_pm, rng))
            rng.shuffle(new_pop)
            P = new_pop
            pm_eff = min(pm * pm_boost, 0.5)
            last_improve_gen = gen  # сброс счётчика стагнации
            continue
        # --------------------------------------------------------------------

        order = np.argsort(-Fa, kind="stable")
        new_pop = [P[i] for i in order[:n_elite]]
        target = pop - n_mem
        while len(new_pop) < target:
            p1 = tournament(P, F, tourn, rng)
            p2 = tournament(P, F, tourn, rng)
            c1, c2 = crossover(p1, p2, rng) if rng.random() < pc else (p1, p2)
            new_pop.append(mutate(c1, sizes, pm_eff, rng))
            if len(new_pop) < target:
                new_pop.append(mutate(c2, sizes, pm_eff, rng))
        if n_mem and memory:
            pool = [g for _, g in memory.values()]
            new_pop.extend(rng.sample(pool, min(n_mem, len(pool))))
        while len(new_pop) < pop:
            p1 = tournament(P, F, tourn, rng)
            p2 = tournament(P, F, tourn, rng)
            new_pop.append(mutate(crossover(p1, p2, rng)[0], sizes, pm_eff, rng))
        P = new_pop

    return dict(
        rec={k: np.asarray(v, dtype=float) for k, v in rec.items()},
        final_best=best_sf,
        final_pop=P,
        feasible_final=count_feasible(ev, P, problem),
        unique_final=rec["unique"][-1] if rec["unique"] else 0.0,
        conv_gen=convergence_generation(rec["best_so_far"]),
        seconds=time.time() - t0,
        memory_size=len(memory),
        distinct_points=len(ev.touched),
        budget_exhausted=stopped,
        best_g=ev.best_g,
        stall_restarts=stall_restarts,
        final_unique=rec["unique"][-1] if rec["unique"] else 0.0,
    )


# ---------------------------------------------------------------------------
# Драйвер эксперимента
# ---------------------------------------------------------------------------

def _default_experiments(pop_default: int) -> Dict[str, Dict[str, dict]]:
    d = dict(pop=pop_default, pc=0.9, pm=0.05, elite_pct=0.01,
             tourn=3, mem_size=0, mem_frac=0.0, source="grid")
    return {
        "3B-1_population": {f"pop={p}": dict(d, pop=p) for p in (30, 60, 120, 240)},
        "3B-2_operators": {f"pm={p}_pc={c}": dict(d, pm=p, pc=c)
                           for p in (0.01, 0.05, 0.15) for c in (0.6, 0.9)},
        "3B-3_elitism": {f"elite={e*100:g}%": dict(d, elite_pct=e)
                         for e in (0.0, 0.01, 0.05)},
        "3B-4_memory": {f"mem_frac={m}": dict(d, mem_size=20 if m else 0, mem_frac=m)
                        for m in (0.0, 0.1, 0.2)},
    }


def run_lab3(fn_tune, fn_val, genes_grid: Genes, seeds, gens: int, pop: int,
             budget: int, use_llm: bool, out_dir,
             n_values: int = 9, experiments=None, problem: Optional[str] = None,
             strict_llm: bool = True) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    problem = problem or CFG.PROBLEM_NAME
    exps = _default_experiments(pop)

    # 3B-5: источник генов (grid/blind/llm)
    llm_agent: Optional[LLMGeneAgent] = None
    sources = ["grid", "blind"]
    if use_llm:
        try:
            llm_agent = LLMGeneAgent(seed=seeds[0] if seeds else 42, strict=strict_llm)
            if not llm_agent.degraded:
                sources.append("llm")
        except RuntimeError as e:
            print(f"[!] LLM недоступна: {e}. Источник 'llm' пропущен.")
    exps["3B-5_gene_source"] = {
        f"source={s}": dict(pop=pop, pc=0.9, pm=0.05, elite_pct=0.01,
                            tourn=3, mem_size=0, mem_frac=0.0, source=s)
        for s in sources
    }

    if experiments:
        exps = {k: v for k, v in exps.items()
                if any(k.startswith(e) for e in experiments)}

    rows: List[dict] = []
    curves: Dict[tuple, List[dict]] = {}
    gstats: List[dict] = []
    gcache: Dict[tuple, Genes] = {}

    def get_genes(source: str, seed: int) -> Genes:
        key = (source, seed)
        if key not in gcache:
            g, st = build_genes(source, seed, llm_agent, n_values, co.GRID)
            gcache[key] = g
            gstats.append(dict(seed=seed, **st))
        return gcache[key]

    degraded = bool(llm_agent and llm_agent.degraded)

    for exp_name, configs in exps.items():
        for cfg_name, cfg in configs.items():
            cfg = dict(cfg)
            source = cfg.pop("source", "grid")
            for seed in seeds:
                genes = get_genes(source, seed)
                ev = GenoEval(fn_tune, genes, budget)
                try:
                    res = run_ga(
                        ev, genes, gens=gens, seed=seed,
                        problem=problem, **cfg,
                        stall_patience=getattr(CFG, "DEFAULT_STALL_PATIENCE_LB3", 8),
                        restart_frac=getattr(CFG, "DEFAULT_RESTART_FRAC_LB3", 0.30),
                        diversity_floor=getattr(CFG, "DEFAULT_DIVERSITY_FLOOR_LB3", 0.15),
                        pm_boost=getattr(CFG, "DEFAULT_PM_BOOST_LB3", 3.0),
                        max_stall_restarts=getattr(CFG, "DEFAULT_MAX_STALL_RESTARTS_LB3", 3),
                    )
                except Exception as e:
                    print(f"[!] {exp_name}/{cfg_name} seed={seed} упал: {e}")
                    continue

                best_g = res["best_g"]
                val_F = fn_val(genes.decode(best_g))["F"] if best_g is not None else np.nan

                # метод/алго/вариант — структура как в ЛБ2 для co.summarize
                method = source if exp_name == "3B-5_gene_source" else "grid"
                rows.append(dict(
                    experiment=exp_name, config=cfg_name,
                    method=method, algo="GA", variant=cfg_name,
                    source=source, seed=seed,
                    tune_F=res["final_best"], val_F=val_F,
                    evals=res["distinct_points"], seconds=res["seconds"],
                    conv_gen=res["conv_gen"],
                    feasible_final=res["feasible_final"],
                    unique_final=res["unique_final"],
                    distinct_points=res["distinct_points"],
                    budget_exhausted=res["budget_exhausted"],
                    stall_restarts=res.get("stall_restarts", 0),
                    final_unique=res.get("final_unique", res["unique_final"]),
                    best_g=best_g,
                ))
                curves.setdefault((exp_name, cfg_name), []).append(res["rec"])

            sub = [r["tune_F"] for r in rows
                   if r["experiment"] == exp_name and r["config"] == cfg_name]
            uniq = [r["final_unique"] for r in rows
                    if r["experiment"] == exp_name and r["config"] == cfg_name]
            rst = [r["stall_restarts"] for r in rows
                   if r["experiment"] == exp_name and r["config"] == cfg_name]
            if sub:
                print(f"[lab3] {exp_name:20} {cfg_name:22} "
                      f"mean={np.mean(sub):.5f} max={np.max(sub):.5f} "
                      f"uniq={np.mean(uniq):.2f} restarts={np.mean(rst):.1f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "lab3_runs.csv", index=False)

    if gstats:
        pd.DataFrame(gstats).to_csv(out / "lab3_gene_stats.csv", index=False)

    # Сводки через общий co.summarize (как в ЛБ1/ЛБ2)
    by_method = co.summarize(df, ["method"]) if not df.empty else df
    by_method.to_csv(out / "lab3_summary.csv", index=False)
    detail = co.summarize(df, ["experiment", "config"]) if not df.empty else df
    detail.to_csv(out / "lab3_summary_detail.csv", index=False)

    # Метаданные прогона
    (out / "run_metadata.json").write_text(
        json.dumps({
            "degraded": degraded, "use_llm": use_llm,
            "seeds": list(seeds), "gens": gens, "pop": pop,
            "budget": budget, "n_values": n_values,
            "experiments": list(exps.keys()),
        }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Журнал LLM
    if llm_agent is not None:
        (out / "llm-log.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False, default=str) for x in llm_agent.log),
            encoding="utf-8")
        (out / "llm_stats.json").write_text(
            json.dumps(llm_agent.get_stats(), indent=2, ensure_ascii=False),
            encoding="utf-8")

    # Графики
    plot_lab3(curves, exps, out)

    print("\n" + "=" * 80)
    print("ЛБ3: сводка по методу (структура как в ЛБ1/ЛБ2)")
    if not by_method.empty:
        print(by_method.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("=" * 80)
    return df


# ---------------------------------------------------------------------------
# Графики: среднее ± 1 std по прогонам, по поколениям (§9.4/§9.6)
# ---------------------------------------------------------------------------

def plot_lab3(curves: Dict[tuple, List[dict]], exps: dict, out_dir: Path):
    """
    Рисует графики сходимости для каждого эксперимента ЛБ3.

    Обрабатывает кривые РАЗНОЙ длины (ранний стоп по stall_patience обрезает
    часть прогонов): добиваем каждую кривую её последним значением
    (плато best-so-far — корректно для графиков сходимости ГА, после раннего
    стопа best не меняется). Это позволяет np.mean(axis=0) не падать на
    inhomogeneous shape.
    """
    if not curves:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _pad_last(arrs):
        """Добить кривые разной длины последним значением до max_len."""
        arrs_f = [np.asarray(a, dtype=float) for a in arrs if len(a)]
        if not arrs_f:
            return None, None, None
        max_len = max(len(a) for a in arrs_f)
        padded = np.full((len(arrs_f), max_len), np.nan)
        for i, a in enumerate(arrs_f):
            padded[i, :len(a)] = a
            if len(a) < max_len:
                padded[i, len(a):] = a[-1]   # плато best-so-far
        m = np.mean(padded, axis=0)
        s = np.std(padded, axis=0)
        x = np.arange(1, max_len + 1)
        return m, s, x

    for exp_name, configs in exps.items():
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
        for cfg_name in configs:
            recs = curves.get((exp_name, cfg_name))
            if not recs:
                continue
            for ax, key, title in zip(
                    axes, ("best", "mean", "var"),
                    ("Лучшая особь поколения",
                     "Средняя по популяции",
                     "Дисперсия F (разнообразие)")):
                arrs = [r[key] for r in recs if len(r[key])]
                m, s, x = _pad_last(arrs)
                if m is None:
                    continue
                ax.plot(x, m, label=cfg_name, linewidth=1.5)
                ax.fill_between(x, m - s, m + s, alpha=0.15)
                ax.set_title(title)
                ax.set_xlabel("поколение")
                ax.grid(True, alpha=0.3)
        axes[2].set_yscale("symlog", linthresh=1e-9)
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{exp_name}: среднее ± 1 std по прогонам")
        fig.tight_layout()
        plt.show()
        fig.savefig(out_dir / f"lab3_{exp_name}.png", dpi=150)
        plt.close(fig)
        print(f"  [график] {out_dir / f'lab3_{exp_name}.png'}")