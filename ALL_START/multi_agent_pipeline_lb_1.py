# multi_agent_pipeline_lb_1.py — ЛБ1: аукцион агентов (трек B, ExAI)
from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from config import CFG
import common_objective as co


def _ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------- JSON-контракт и критик ----------

def generate_schema_json(out_dir: Path) -> dict:
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "cache-advisor-proposal",
        "type": "object",
        "required": ["kind", "agent", "problem", "candidate", "bid"],
        "properties": {
            "kind": {"const": "proposal"},
            "agent": {"type": "string"},
            "problem": {"const": CFG.PROBLEM_NAME},
            "candidate": {
                "type": "object",
                "required": list(CFG.SPACE.keys()),
                "properties": {
                    k: {"type": v["type"], "minimum": v["min"], "maximum": v["max"]}
                    for k, v in CFG.SPACE.items()
                },
            },
            "bid": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string"},
        },
    }
    (out_dir / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    return schema


def critic(msg: dict) -> Tuple[bool, str, Optional[dict]]:
    """Проверяет формат и диапазоны. Качество не оценивает (это задача оракула)."""
    if not isinstance(msg, dict):
        return False, "not_dict", None
    for field in ["kind", "agent", "problem", "candidate", "bid"]:
        if field not in msg:
            return False, f"missing_{field}", None
    if msg["kind"] != "proposal" or msg["problem"] != CFG.PROBLEM_NAME:
        return False, "wrong_kind_problem", None
    if isinstance(msg["bid"], bool) or not isinstance(msg["bid"], (int, float)) \
            or not (0 <= msg["bid"] <= 1):
        return False, "bid_out_of_range", None
    c = msg["candidate"]
    if not isinstance(c, dict):
        return False, "candidate_not_dict", None
    valid_c = {}
    for k, rules in CFG.SPACE.items():
        if k not in c:
            return False, f"missing_param_{k}", None
        val = c[k]
        if rules["type"] == "int":
            ok = isinstance(val, int) and not isinstance(val, bool)
        else:
            ok = isinstance(val, (int, float)) and not isinstance(val, bool)
        if not ok or not (rules["min"] <= val <= rules["max"]):
            return False, f"invalid_{k}", None
        valid_c[k] = val
    return True, "ok", valid_c


# ---------- Оракул (счётчик уникальных оценок) ----------

class Oracle:
    def __init__(self, eval_fn):
        self.eval_fn = eval_fn
        self.cache: Dict[tuple, dict] = {}
        self.calls = 0          # число уникальных оценок в этом прогоне

    def evaluate(self, candidate: dict) -> dict:
        key = tuple(sorted(candidate.items()))
        if key not in self.cache:
            self.cache[key] = self.eval_fn(candidate)
            self.calls += 1
        return self.cache[key]


# ---------- Агенты ----------

class Agent:
    def __init__(self, name: str):
        self.name = name
        self.wins = 0
        self.tries = 0

    def get_bid(self) -> float:
        # ставка по репутации: доля побед со сглаживанием, а не «уверенность» агента
        return (self.wins + 1) / (self.tries + 2)

    def mark_verdict(self, accepted: bool, reason: str, **extra) -> None:
        return None


class RandomAgent(Agent):
    def propose(self, best_known):
        c = {}
        for k, rules in CFG.SPACE.items():
            if rules["type"] == "int":
                c[k] = random.randint(rules["min"], rules["max"])
            else:
                c[k] = random.uniform(rules["min"], rules["max"])
        return {"kind": "proposal", "agent": self.name, "problem": CFG.PROBLEM_NAME,
                "candidate": c, "bid": self.get_bid(), "reason": "random"}


class LocalAgent(Agent):
    def propose(self, best_known):
        if best_known is None:
            return RandomAgent.propose(self, None)
        c = dict(best_known)
        k = random.choice(list(CFG.SPACE.keys()))
        rules = CFG.SPACE[k]
        delta = (rules["max"] - rules["min"]) * 0.1
        if rules["type"] == "int":
            c[k] = max(rules["min"], min(rules["max"], c[k] + random.randint(-2, 2)))
        else:
            c[k] = max(rules["min"], min(rules["max"], c[k] + random.gauss(0, delta)))
        return {"kind": "proposal", "agent": self.name, "problem": CFG.PROBLEM_NAME,
                "candidate": c, "bid": self.get_bid(), "reason": "local_search"}


class ExpertAgent(Agent):
    # все значения входят в общую сетку (DEFAULT_GRID)
    EXPERT_CONFIGS = [
        {"hint_k": 32, "hint_period_s": 5.0, "hybrid_alpha": 0.5, "rrf_k": 60, "vote_w": 0.5},
        {"hint_k": 128, "hint_period_s": 60.0, "hybrid_alpha": 0.5, "rrf_k": 10, "vote_w": 0.5},
    ]

    def __init__(self, name: str = "expert"):
        super().__init__(name)
        self.idx = 0

    def propose(self, best_known):
        if self.idx >= len(self.EXPERT_CONFIGS):
            return None
        c = dict(self.EXPERT_CONFIGS[self.idx])
        self.idx += 1
        return {"kind": "proposal", "agent": self.name, "problem": CFG.PROBLEM_NAME,
                "candidate": c, "bid": self.get_bid(), "reason": "expert_knowledge"}


class LLMAgent(Agent):
    """LLM-агент. Без Ollama не запускается: заглушки нет, чтобы не выдавать её за LLM."""

    def __init__(self, name: str = "llm", seed: int = 42, strict: bool = True):
        super().__init__(name)
        self.seed = int(seed)
        self.url = CFG.OLLAMA_URL
        self.model = CFG.OLLAMA_MODEL
        self.timeout = CFG.OLLAMA_TIMEOUT
        self.degraded = False
        self.llm_log: List[Dict[str, Any]] = []
        self.real_calls = 0
        self.errors = 0
        self._cur: Dict[str, Any] = {}

        if not self._check_ollama():
            if strict:
                raise RuntimeError(f"Ollama или модель {self.model} недоступны. Запустить Ollama.")
            else:
                # Деградация: агент помечается как недоступный, но не падает
                self.degraded = True
                self.llm_log.append({
                    "ts": _ts(),
                    "model": self.model,
                    "prompt": None,
                    "response": None,
                    "accepted": False,
                    "reason": "ollama_unavailable_at_init",
                })
                print(f"[LLMAgent]  Ollama недоступна → режим деградации (агент будет молчать)")
                return
        print(f"[LLMAgent] Ollama доступна, использую {self.model}")

    def _check_ollama(self) -> bool:
        try:
            base = self.url.replace("/api/generate", "")
            r = requests.get(f"{base}/api/tags", timeout=5)
            r.raise_for_status()
            return self.model in [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return False

    def mark_verdict(self, accepted: bool, reason: str, **extra) -> None:
        if self._cur:
            self._cur.update(accepted=accepted, reason=reason, **extra)

    def _ask(self, prompt: str, step: int) -> Optional[str]:
        rec = {"ts": _ts(), "model": self.model, "step": step, "prompt": prompt,
               "response": None, "accepted": None, "reason": "pending"}
        self.llm_log.append(rec)
        self._cur = rec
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
                print(f"  Попытка {attempt}/2 не удалась: {type(e).__name__}")
                if attempt == 1:
                    time.sleep(2)
        self.errors += 1
        rec.update(accepted=False, reason=f"request_error: {type(last_err).__name__}")
        return None

    def _build_prompt(self, best_known, step: int) -> str:
        lines = [
            f"Шаг аукциона: {step}. Ты — агент в мультиагентной системе оптимизации "
            "параметров гибридной политики кэша страниц ОС.",
            "Предложи НОВУЮ конфигурацию параметров для максимизации Hit Ratio.",
            "Параметры:",
        ]
        for param, rules in CFG.SPACE.items():
            desc = "целое число" if rules["type"] == "int" else "число"
            lines.append(f"- {param}: {desc} от {rules['min']} до {rules['max']}")
        if best_known:
            lines += ["", f"Лучшая известная конфигурация: {best_known}",
                      "Предложи конфигурацию, которая отличается от неё."]
        else:
            lines += ["", "Это первый шаг. Предложи разумную начальную конфигурацию."]
        lines += [
            "",
            "Ответь СТРОГО в формате JSON (без markdown):",
            '{"candidate": {"hint_k": <целое>, "hint_period_s": <число>, '
            '"hybrid_alpha": <число>, "rrf_k": <целое>, "vote_w": <число>}, '
            '"reason": "<кратко>"}',
            "Важно: hint_k и rrf_k должны быть ЦЕЛЫМИ числами.",
        ]
        return "\n".join(lines) + "\n"

    def _parse(self, text: str) -> Optional[dict]:
        s, e = text.find("{"), text.rfind("}") + 1
        if s < 0 or e <= s:
            raise ValueError("JSON не найден")
        data = json.loads(text[s:e])
        if not isinstance(data, dict):
            raise ValueError("ответ не JSON-объект")
        if "candidate" not in data:
            data = {"candidate": data}
        return {"kind": "proposal", "agent": self.name, "problem": CFG.PROBLEM_NAME,
                "candidate": data["candidate"],
                "bid": self.get_bid(),                     # ставка по репутации
                "reason": str(data.get("reason", "llm_generated"))}

    def propose(self, best_known, step: int = 0) -> Optional[dict]:
        if self.degraded:
            return None  # В режиме деградации агент не генерирует кандидатов
        text = self._ask(self._build_prompt(best_known, step), step)
        if text is None:
            return None
        try:
            msg = self._parse(text)
        except Exception as e:
            self.errors += 1
            self._cur.update(accepted=False, reason=f"parse_error: {e}")
            return None
        self.real_calls += 1
        return msg

    def get_stats(self) -> dict:
        return {
            "real_calls": self.real_calls,
            "errors": self.errors,
            "log_entries": len(self.llm_log),
            "accepted": sum(r.get("accepted") is True for r in self.llm_log),
            "rejected": sum(r.get("accepted") is False for r in self.llm_log),
            "won": sum(r.get("won") is True for r in self.llm_log),
        }


# ---------- Аукционы: возвращают (индекс победителя, цена); ничьи разрешает rng ----------

def _pick(cands: List[int], rng: random.Random) -> int:
    return cands[0] if len(cands) == 1 else rng.choice(cands)


def auction_english(bids: List[float], rng: random.Random, step: float = 0.01):
    active = [i for i, b in enumerate(bids) if b > 0]
    if not active:
        return None, 0.0
    price = 0.0
    while len(active) > 1:
        nxt = [i for i in active if bids[i] >= price + step]
        if not nxt:
            break
        active = nxt
        price += step
    return _pick(active, rng), price


def auction_first_price(bids: List[float], rng: random.Random):
    valid = [i for i, b in enumerate(bids) if b > 0]
    if not valid:
        return None, 0.0
    top = max(bids[i] for i in valid)
    return _pick([i for i in valid if bids[i] == top], rng), top


def auction_vickrey(bids: List[float], rng: random.Random):
    valid = [i for i, b in enumerate(bids) if b > 0]
    if not valid:
        return None, 0.0
    order = sorted(valid, key=lambda i: bids[i], reverse=True)
    top = bids[order[0]]
    winner = _pick([i for i in valid if bids[i] == top], rng)
    return winner, (bids[order[1]] if len(order) > 1 else 0.0)


AUCTIONS = {"english": auction_english, "first_price": auction_first_price,
            "vickrey": auction_vickrey}
_ROTATE = ["english", "first_price", "vickrey"]


# ---------- Цикл аукциона ----------

def run_lab1(g, cap: int, base_hr: float, budget: int = 50, seed: int = 42,
             out_dir: Optional[Path] = None, use_llm: bool = True,
             auction_type: str = "rotate", strict_llm: bool = True) -> Tuple[List[dict], Optional[dict], Path]:
    """
    Аукцион на tuning-группе. budget — число УНИКАЛЬНЫХ оценок оракула.
    Все кандидаты привязываются к общей сетке (co.snap) до оценки.
    """
    if auction_type != "rotate" and auction_type not in AUCTIONS:
        raise ValueError(f"неизвестный auction_type: {auction_type}")

    random.seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed * 7919 + 1)

    out_dir = Path(out_dir) if out_dir is not None else Path(CFG.OUT_DIR_1)
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_schema_json(out_dir)

    oracle = Oracle(co.make_objective(g, cap, base_hr))

    agents: List[Agent] = [RandomAgent("random"), LocalAgent("local"), ExpertAgent("expert")]
    llm_agent: Optional[LLMAgent] = None
    degraded = False

    if use_llm:
        try:
            llm_agent = LLMAgent("llm", seed=seed, strict=strict_llm)
            agents.append(llm_agent)
            if llm_agent.degraded:
                degraded = True
                use_llm = False
                print(f"[!] LLM в режиме деградации. Прогон продолжится без LLM.")
        except RuntimeError as e:
            print(f"[!] LLM недоступна: {e}. Деградация к режиму без LLM.")
            degraded = True
            use_llm = False

    best_F, best_config = -math.inf, None
    history: List[dict] = []
    critic_log: List[dict] = []
    step = 0
    max_steps = max(1, budget) * 20
    t0 = time.perf_counter()

    print(f"\nАукцион ({auction_type}). Бюджет: {budget} уникальных оценок. "
          f"Кэш: {cap} стр. LLM: {'вкл' if use_llm else 'выкл'}, seed={seed}")

    while oracle.calls < budget and step < max_steps:
        step += 1
        proposals = []
        for agent in agents:
            if isinstance(agent, LLMAgent):
                msg = agent.propose(best_config, step=step)
            else:
                msg = agent.propose(best_config)
            if msg is None:
                continue
            ok, reason, valid_c = critic(msg)
            if not ok:
                agent.mark_verdict(False, f"critic:{reason}")
                critic_log.append({"ts": _ts(), "step": step, "agent": agent.name,
                                   "status": "rejected", "reason": reason,
                                   "candidate": msg.get("candidate")})
                continue
            valid_c = co.snap(valid_c)
            agent.mark_verdict(True, "ok", won=False)
            proposals.append((agent, msg, valid_c))

        if not proposals:
            continue

        bids = [msg["bid"] for _, msg, _ in proposals]
        name = _ROTATE[(step - 1) % 3] if auction_type == "rotate" else auction_type
        winner_idx, price = AUCTIONS[name](bids, rng)
        if winner_idx is None:
            continue

        win_agent, _, win_config = proposals[winner_idx]
        metrics = oracle.evaluate(win_config)
        F = metrics["F"]

        win_agent.tries += 1
        if F > best_F:
            best_F, best_config = F, win_config
            win_agent.wins += 1
        win_agent.mark_verdict(True, "won_auction", won=True, F=F, auction=name, price=price)

        history.append({"step": step, "agent": win_agent.name, "auction": name,
                        "price": price, "F": F, "best_F": best_F,
                        "hr": metrics["hit_ratio"], "unique_evals": oracle.calls})
        critic_log.append({"ts": _ts(), "step": step, "agent": win_agent.name,
                           "status": "accepted", "F": F, "auction": name,
                           "candidate": win_config})
        print(f"Шаг {step:3d} (оценок {oracle.calls:3d}) | {name:11} | победил: "
              f"{win_agent.name:6} | F={F:+.5f} | Best_F={best_F:+.5f}")

    elapsed = time.perf_counter() - t0
    if oracle.calls < budget:
        print(f"[!] Бюджет не исчерпан: {oracle.calls}/{budget} оценок за {step} шагов")

    pd.DataFrame(history).to_csv(out_dir / "lab1_history.csv", index=False)
    llm_log = llm_agent.llm_log if llm_agent else []
    (out_dir / "llm-log.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False, default=str) for x in llm_log),
        encoding="utf-8")
    (out_dir / "critic-log.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False, default=str) for x in critic_log),
        encoding="utf-8")

    rejected = [r for r in critic_log if r["status"] == "rejected"]
    llm_stats = llm_agent.get_stats() if llm_agent else {}
    summary = {
        "seed": seed,
        "auction_type": auction_type,
        "use_llm": use_llm,
        "llm_real": use_llm and not degraded,
        "degraded": degraded,
        "budget": budget,
        "evals": oracle.calls,
        "steps": step,
        "best_F": None if best_config is None else best_F,
        "best_config": best_config,
        "time_s": elapsed,
        "critic_rejected": len(rejected),
        "critic_reject_reasons": dict(Counter(r["reason"] for r in rejected)),
        "wins_by_agent": dict(Counter(h["agent"] for h in history)),
        "llm": llm_stats,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if llm_agent:
        (out_dir / "llm_stats.json").write_text(
            json.dumps(llm_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_lab1(history, out_dir, seed, auction_type)
    print(f"\nГотово. Лучший F (tuning): {best_F:+.5f}, конфигурация: {best_config}")
    print(f"Шагов: {step}, уникальных оценок: {oracle.calls}, время: {elapsed:.1f} с, "
          f"отклонено критиком: {len(rejected)}")
    return history, best_config, out_dir


def plot_lab1(history: List[dict], out_dir: Path, seed: int, auction_type: str):
    if not history:
        return
    df = pd.DataFrame(history)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.plot(df["unique_evals"], df["best_F"], marker="o", linewidth=2, markersize=4)
    ax1.set_xlabel("Уникальных оценок")
    ax1.set_ylabel("Best_F (tuning)")
    ax1.set_title("Динамика лучшего F")
    ax1.grid(True, alpha=0.3)
    counts = df["agent"].value_counts()
    ax2.bar(counts.index, counts.values, edgecolor="black")
    ax2.set_title("Победы агентов")
    ax2.set_ylabel("Раундов")
    fig.suptitle(f"ЛБ1: аукцион={auction_type}, seed={seed}")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "lab1_results.png", dpi=150)
    plt.show()
    plt.close(fig)