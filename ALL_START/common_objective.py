# common_objective.py — общие данные, сетка, целевая функция и сводка для ЛБ1 и ЛБ2
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

import simulator_body
from config import CFG

GRID = {k: sorted(v) for k, v in CFG.DEFAULT_GRID.items()}   # единая сетка для обеих лаб
BUDGET = CFG.DEFAULT_BUDGET_LB1                              # уникальных оценок на прогон
SIM_SEED = 42

_ARGS = SimpleNamespace(
    group_col="auto", max_events=30000, min_events=1000,
    cap_s=3600.0, warmup_frac=0.0, seed=SIM_SEED,
    ttl_s=3.0, t_hit_us=0.1, t_miss_us=100.0,
)
_MEMO: dict = {}   # общий кэш оценок: одна конфигурация считается один раз на весь эксперимент


def _first_group(df, pred):
    groups = simulator_body.build_groups(df, pred, _ARGS)
    if not groups:
        raise RuntimeError("пустая группа: проверьте данные")
    return groups[list(groups)[0]]


def load_splits() -> dict:
    """Одна трасса, один сплит 50/50 по времени, одна ёмкость и одна база (LRU)."""
    df = simulator_body.read_table(CFG.TRACE_PATH)
    pred = np.load(CFG.PRED_PATH)
    if len(df) != len(pred):
        raise ValueError(f"трасса ({len(df)}) и предсказания ({len(pred)}) разной длины")

    rows = _first_group(df, pred)["rows"]
    half = len(rows) // 2
    t_idx, v_idx = rows[:half], rows[half:]

    g_tune = _first_group(df.iloc[t_idx].reset_index(drop=True), pred[t_idx])
    g_val = _first_group(df.iloc[v_idx].reset_index(drop=True), pred[v_idx])

    cap = max(1, int(round(g_tune["uniq"] * CFG.FRAC)))
    base_tune = simulator_body.simulate_one(g_tune, CFG.BASE_POLICY, cap, _ARGS)["hit_ratio"]
    base_val = simulator_body.simulate_one(g_val, CFG.BASE_POLICY, cap, _ARGS)["hit_ratio"]
    return dict(tune=g_tune, val=g_val, cap=cap, base_tune=base_tune, base_val=base_val)

def snap(candidate: dict) -> dict:
    """Привязка кандидата к общей сетке (ближайшее допустимое значение)."""
    out = {}
    for k, v in candidate.items():
        best = min(GRID[k], key=lambda x: abs(x - v))
        out[k] = int(best) if CFG.SPACE[k]["type"] == "int" else float(best)
    return out


def make_objective(g, cap: int, base_hr: float, label: str = "tune"):
    """Единая целевая функция F = (HR - base) - GAMMA * FRAC / T для всех лаб.
    label ('tune'/'val') фиксирует ключ кэша, чтобы id(g) не переиспользовался
    после сборки мусора и не возвращал протухшие результаты."""
    def fn(candidate: dict) -> dict:
        c = snap(candidate)
        key = (label, cap, tuple(sorted(c.items())))
        if key in _MEMO:
            return _MEMO[key]
        sim = SimpleNamespace(
            seed=SIM_SEED, warmup_frac=0.0, ttl_s=3.0, t_hit_us=0.1, t_miss_us=100.0,
            hint_k=c["hint_k"], hybrid_mode=CFG.HYBRID_MODE, hybrid_alpha=c["hybrid_alpha"],
            hint_period_s=c["hint_period_s"], hint_latency_s=0.0,
            rrf_k=c["rrf_k"], vote_w=c["vote_w"],
        )
        hr = simulator_body.simulate_one(g, "H-LRU", cap, sim)["hit_ratio"]
        cost = CFG.GAMMA * (CFG.FRAC / max(c["hint_period_s"], 0.05))
        res = {"F": (hr - base_hr) - cost, "hit_ratio": hr, "cost": cost}
        _MEMO[key] = res
        return res
    return fn


def summarize(df: pd.DataFrame, by) -> pd.DataFrame:
    """Единая таблица для §9: одинаковые колонки в ЛБ1 и ЛБ2."""
    spec = dict(
        n=("seed", "count"),
        tune_mean=("tune_F", "mean"),
        val_mean=("val_F", "mean"),
        val_median=("val_F", "median"),
        val_std=("val_F", "std"),
        val_best=("val_F", "max"),
        evals_mean=("evals", "mean"),
        seconds_mean=("seconds", "mean"),
    )
    if "critic_rejected" in df.columns:
        spec["critic_rejected_mean"] = ("critic_rejected", "mean")
    return df.groupby(by).agg(**spec).reset_index()