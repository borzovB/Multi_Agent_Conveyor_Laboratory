# multi_agent_pipeline_lb_2.py — ЛБ2: табу-поиск, отжиг, восхождение на общей сетке
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt

from config import CFG
from config import CFG
import common_objective as co

# Импорт общего критика из ЛБ1 для проверки кандидатов
try:
    from multi_agent_pipeline_lb_1 import critic as _critic
except ImportError:
    _critic = None
    print("[!] Не удалось импортировать critic из lb_1, используется встроенная проверка")

GENE_ORDER = list(CFG.SPACE.keys())
EPS = 1e-12


class BudgetExhausted(Exception):
    pass


# ---------- Генотипы: индексы в общей сетке ----------

class Genes:
    def __init__(self, lists: Dict[str, list]):
        self.lists = {n: list(lists[n]) for n in GENE_ORDER}
        self.sizes = [len(self.lists[n]) for n in GENE_ORDER]

    def decode(self, geno) -> dict:
        return {n: self.lists[n][i] for n, i in zip(GENE_ORDER, geno)}

    def encode(self, cand: dict) -> tuple:
        c = co.snap(cand)
        return tuple(self.lists[n].index(c[n]) for n in GENE_ORDER)

    def random_geno(self, rng: random.Random) -> tuple:
        return tuple(rng.randrange(s) for s in self.sizes)

    def neighbors(self, geno) -> list:
        out = []
        for d, s in enumerate(self.sizes):
            for v in range(s):
                if v != geno[d]:
                    out.append((d, geno[d], v, geno[:d] + (v,) + geno[d + 1:]))
        return out


# ---------- Оценка с бюджетом уникальных точек на прогон ----------

class GenoEval:
    def __init__(self, fn, genes: Genes, budget: int):
        self.fn = fn
        self.genes = genes
        self.budget = budget
        self.vals: Dict[tuple, float] = {}
        self.best_f = -math.inf
        self.best_g = None
        self.best_at = 0          # на какой уникальной оценке найден лучший

    def f(self, g) -> float:
        if g not in self.vals:
            if len(self.vals) >= self.budget:
                raise BudgetExhausted
            v = float(self.fn(self.genes.decode(g))["F"])
            self.vals[g] = v
            if v > self.best_f:
                self.best_f, self.best_g, self.best_at = v, g, len(self.vals)
        return self.vals[g]

    def f_many(self, genos) -> List[float]:
        return [self.f(g) for g in genos]


# ---------- Алгоритмы ----------

def hill_climb(ev: GenoEval, start, iters: int):
    x = start
    fx = ev.f(x)
    for _ in range(iters):
        nb = ev.genes.neighbors(x)
        fs = ev.f_many([n[3] for n in nb])
        i = int(np.argmax(fs))
        if fs[i] <= fx + EPS:
            break
        x, fx = nb[i][3], fs[i]


def tabu_search(ev: GenoEval, start, iters: int, tenure: int, seed: int):
    rng = random.Random(f"tabu-{seed}")
    x = start
    fx = ev.f(x)
    expiry: Dict[tuple, int] = {}
    for it in range(iters):
        nb = ev.genes.neighbors(x)
        fs = ev.f_many([n[3] for n in nb])
        top, top_f = [], -math.inf
        for i, (d, old, new, y) in enumerate(nb):
            tabu = expiry.get((d, new), -1) > it
            if tabu and fs[i] <= ev.best_f + EPS:      # аспирация: запрет снимается, если лучше рекорда
                continue
            if fs[i] > top_f + EPS:
                top, top_f = [i], fs[i]
            elif abs(fs[i] - top_f) <= EPS:
                top.append(i)
        if top:
            i = rng.choice(top)
        else:   # все ходы запрещены: берём ход с самым старым запретом
            i = min(range(len(nb)),
                    key=lambda j: (expiry.get((nb[j][0], nb[j][2]), -1), -fs[j]))
        d, old, new, y = nb[i]
        expiry[(d, old)] = it + tenure
        x, fx = y, fs[i]


def simulated_annealing(ev: GenoEval, start, iters: int, T0: float, alpha: float, seed: int):
    rng = random.Random(f"sa-{seed}")
    sizes = ev.genes.sizes
    movable = [d for d, s in enumerate(sizes) if s > 1]
    x = start
    fx = ev.f(x)
    T = T0
    for _ in range(iters):
        d = rng.choice(movable)
        v = rng.randrange(sizes[d] - 1)
        v += v >= x[d]
        y = x[:d] + (v,) + x[d + 1:]
        fy = ev.f(y)
        delta = fy - fx
        if delta >= 0 or (T > 1e-300 and rng.random() < math.exp(delta / T)):
            x, fx = y, fy
        T *= alpha


def estimate_delta(fn, genes: Genes, seed: int = 42, n: int = 200) -> float:
    """Единица температуры T_0. Предварительный шаг, в бюджет прогонов не входит."""
    rng = random.Random(f"delta-{seed}")
    ds = []
    for _ in range(n):
        g = genes.random_geno(rng)
        _, _, _, y = rng.choice(genes.neighbors(g))
        d = abs(fn(genes.decode(y))["F"] - fn(genes.decode(g))["F"])
        if d > EPS:
            ds.append(d)
    return float(np.mean(ds)) if ds else 1.0


# ---------- LLM: стартовые точки (обязательный режим, без заглушки) ----------

class LLMStartAgent:
    def __init__(self, seed: int):
        self.seed = int(seed)
        self.url = CFG.OLLAMA_URL
        self.model = CFG.OLLAMA_MODEL
        self.timeout = CFG.OLLAMA_TIMEOUT
        self.degraded = False
        if not self._check():
            self.degraded = True
            self.log.append({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "model": self.model, "step": 0, "prompt": None,
                "response": None, "accepted": False,
                "reason": "ollama_unavailable_at_init",
            })
            print(f"[LLMStartAgent]  Ollama недоступна -> режим деградации")
            return
        self.log: List[Dict[str, Any]] = []
        print(f"[LLMStartAgent] Ollama доступна, использую {self.model}")

    def _check(self) -> bool:
        try:
            base = self.url.replace("/api/generate", "")
            r = requests.get(f"{base}/api/tags", timeout=5)
            r.raise_for_status()
            return self.model in [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return False

    def _ask(self, prompt: str, step: int) -> Optional[str]:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "model": self.model, "step": step, "prompt": prompt,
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
        rec.update(accepted=False, reason=f"request_error: {type(last_err).__name__}")
        return None

    @staticmethod
    def _prompt(n: int) -> str:
        lines = ["Ты — генератор стартовых точек для оптимизации параметров гибридной "
                 "политики кэша ОС. Параметры:"]
        for param, rules in CFG.SPACE.items():
            desc = "целое число" if rules["type"] == "int" else "число"
            lines.append(f"- {param}: {desc} от {rules['min']} до {rules['max']}")
        lines += [f"Предложи {n} РАЗНЫХ перспективных конфигураций.",
                  'Ответь СТРОГО JSON: {"proposals": [{"hint_k": 32, "hint_period_s": 5.0, '
                  '"hybrid_alpha": 0.5, "rrf_k": 60, "vote_w": 0.5}]}']
        return "\n".join(lines) + "\n"

    def _parse(self, text: str, genes: Genes) -> List[tuple]:
        """Парсит ответ LLM и проверяет кандидатов через общий critic."""
        s, e = text.find("{"), text.rfind("}") + 1
        if s < 0 or e <= s:
            return []
        try:
            data = json.loads(text[s:e])
        except json.JSONDecodeError:
            return []
        props = data.get("proposals", []) if isinstance(data, dict) else []
        if not isinstance(props, list):
            return []
        out = []
        for p in props:
            if not isinstance(p, dict):
                continue
            # Проверяем, что все параметры из GENE_ORDER присутствуют
            if not all(k in p for k in GENE_ORDER):
                continue
            # Приводим типы
            try:
                cand = {k: (int(p[k]) if CFG.SPACE[k]["type"] == "int" else float(p[k]))
                        for k in GENE_ORDER}
            except (TypeError, ValueError):
                continue

            # Проверяем через общий critic (если доступен)
            if _critic is not None:
                msg = {
                    "kind": "proposal",
                    "agent": "llm-start",
                    "problem": CFG.PROBLEM_NAME,
                    "candidate": cand,
                    "bid": 0.5,
                }
                ok, reason, valid_c = _critic(msg)
                if not ok:
                    continue
                cand = valid_c  # Используем проверенный кандидат

            # Привязываем к сетке
            try:
                geno = genes.encode(cand)
                if geno not in out:
                    out.append(geno)
            except (ValueError, KeyError):
                # Кандидат не попадает в сетку — пропускаем
                continue
        return out

    def starts(self, genes: Genes, n: int, samples: int = 5,
               rng: Optional[random.Random] = None) -> List[tuple]:
        """Генерирует n стартовых точек. При деградации или отсутствии валидных ответов — random."""
        rng = rng or random.Random(0)

        # 1. Режим деградации: сразу random, без запросов к LLM
        if self.degraded:
            print(f"[LLMStartAgent] Деградация: генерирую {n} случайных стартов")
            return [genes.random_geno(rng) for _ in range(n)]

        prompt = self._prompt(n)
        out: List[tuple] = []

        for s in range(samples):
            if len(out) >= n:
                break
            text = self._ask(prompt, s)
            if text is None:
                continue

            got = self._parse(text, genes)

            # Безопасное обновление лога (проверка, что log не пуст)
            if self.log:
                self.log[-1].update(accepted=bool(got),
                                    reason="ok" if got else "no_valid_points")

            for g in got:
                if g not in out:
                    out.append(g)

        # 2. Fallback: если LLM не выдала достаточно точек — добираем случайными
        if len(out) < n:
            print(f"[LLMStartAgent] LLM выдала {len(out)} точек, добираю {n - len(out)} случайных")
            while len(out) < n:
                g = genes.random_geno(rng)
                if g not in out:
                    out.append(g)

        return out[:n]


# ---------- Драйвер эксперимента ----------

def run_lab(fn, genes: Genes, runs: int, iters: int, base_seed: int, budget: int,
            dbar: float, use_llm: bool, out_dir,
            tenures=(5, 10, 20), T0_mults=(10, 100, 1000), alphas=(0.90, 0.95, 0.99)) -> pd.DataFrame:
    """
    runs прогонов с seed = base_seed + r. Каждый прогон алгоритма — не больше budget
    уникальных оценок. Режимы: random_start (всегда) и llm_start (если use_llm).
    При недоступности LLM — деградация к random_start.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    modes = ["random_start"]
    llm_starts: List[tuple] = []
    degraded = False

    if use_llm:
        # Создаём RNG для воспроизводимости
        rng = random.Random(f"llm-fallback-{base_seed}")

        try:
            agent = LLMStartAgent(seed=base_seed)
        except RuntimeError as e:
            # Деградация: LLM недоступна
            print(f"[!] LLM недоступна: {e}. Деградация к random_start.")
            degraded = True
            agent = None

        if agent is not None:
            # Передаём rng для случайных стартов при деградации
            llm_starts = agent.starts(genes, n=runs, rng=rng)

            # Сохраняем журнал LLM
            (out / "llm-log.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False, default=str) for x in agent.log),
                encoding="utf-8")

            # Проверяем деградацию агента
            if agent.degraded:
                degraded = True
                print(f"[!] LLM в режиме деградации. Используем random старты.")
            elif not llm_starts:
                # LLM не выдала валидных точек — fallback к random
                print(f"[!] LLM не выдала валидных точек, используем random старты")
                llm_starts = [genes.random_geno(rng) for _ in range(runs)]
                degraded = True
            else:
                print(f"[lab2] LLM: валидных стартовых точек {len(llm_starts)} (нужно {runs})")
                modes.append("llm_start")

    # Сохраняем метаданные прогона
    (out / "run_metadata.json").write_text(
        json.dumps({
            "degraded": degraded,
            "use_llm": use_llm,
            "base_seed": base_seed,
            "runs": runs,
            "budget": budget,
            "iters": iters,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8")

    variants = (
            [("tabu", f"k={k}", {"tenure": k}) for k in tenures]
            + [("sa", f"T0={m}x,alpha={a}", {"T0m": m, "alpha": a}) for m in T0_mults for a in alphas]
            + [("hill", "steepest", {})]
    )

    rows = []
    for mode in modes:
        for r in range(runs):
            seed = base_seed + r
            if mode == "random_start":
                start = genes.random_geno(random.Random(f"start-{seed}"))
            else:
                start = llm_starts[r % len(llm_starts)]
            for algo, label, kw in variants:
                ev = GenoEval(fn, genes, budget)
                t0 = time.time()
                try:
                    if algo == "tabu":
                        tabu_search(ev, start, iters, kw["tenure"], seed)
                    elif algo == "sa":
                        simulated_annealing(ev, start, iters, kw["T0m"] * dbar, kw["alpha"], seed)
                    else:
                        hill_climb(ev, start, iters)
                except BudgetExhausted:
                    pass
                rows.append(dict(
                    method=mode, algo=algo, variant=label, seed=seed,
                    tune_F=ev.best_f, evals=len(ev.vals), iters_to_best=ev.best_at,
                    seconds=time.time() - t0, best_g=ev.best_g,
                ))
            print(f"[lab2] {mode} seed={seed} готово")

    df = pd.DataFrame(rows)
    df.to_csv(out / "lab2_runs.csv", index=False)

    plot_lab2(df, out)
    return df

def plot_lab2(df: pd.DataFrame, out_dir: Path):
    """График сходимости: лучший F по итерациям для каждого алгоритма."""
    if df.empty:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for mode in df["method"].unique():
        sub = df[df["method"] == mode]
        fig, ax = plt.subplots(figsize=(12, 6))
        for algo in sub["algo"].unique():
            algo_sub = sub[sub["algo"] == algo]
            # Группируем по variant и seed, берём среднее по seed
            for variant in algo_sub["variant"].unique():
                vsub = algo_sub[algo_sub["variant"] == variant]
                mean_f = vsub.groupby("seed")["tune_F"].mean()
                ax.plot(mean_f.values, label=f"{algo}/{variant}")
        ax.set_xlabel("Прогон (seed)")
        ax.set_ylabel("Лучший F (tune)")
        ax.set_title(f"ЛБ2: режим {mode}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"lab2_convergence_{mode}.png", dpi=150)
        plt.show()
        plt.close(fig)