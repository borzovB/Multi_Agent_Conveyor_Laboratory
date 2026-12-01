# Изначально проведем эксперимент с заглушкой будем использовать метод аукциона английскийи и скрытый в начле, а также жадный алгоритм

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import requests
import json
from typing import Optional
import simulator_body
#%%
# Пространство параметрво

SPACE = {
    "hint_k":        {"type": "int", "min": 2, "max": 512},
    "hint_period_s": {"type": "float", "min": 0.1, "max": 60.0},
    "hybrid_alpha":  {"type": "float", "min": 0.0, "max": 1.0},
    "rrf_k":         {"type": "int", "min": 10, "max": 100},
    "vote_w":        {"type": "float", "min": 0.0, "max": 1.0},
}

#%%
# Генерирует schema.json для отчёта

def generate_schema_json():

    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "cache-advisor-proposal",
        "type": "object",
        "required": ["kind", "agent", "problem", "candidate", "bid"],
        "properties": {
            "kind": {"const": "proposal"},
            "agent": {"type": "string"},
            "problem": {"const": "page-cache-ensemble"},
            "candidate": {
                "type": "object",
                "required": list(SPACE.keys()),
                "properties": {k: {"type": v["type"], "minimum": v["min"], "maximum": v["max"]} for k, v in SPACE.items()}
            },
            "bid": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string"}
        }
    }
    Path("schema.json").write_text(json.dumps(schema, indent=2))
    return schema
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
# Оракул для детерминированной оценки

class Oracle:
    def __init__(self, eval_fn):
        self.eval_fn = eval_fn
        self.cache = {}
        self.calls = 0

    def evaluate(self, candidate):
        key = tuple(sorted(candidate.items()))
        if key not in self.cache:
            self.cache[key] = self.eval_fn(candidate)
            self.calls += 1
        return self.cache[key]

# Функция оценки на основе симулятора

def make_real_eval_fn():
    print("[Oracle] Загрузка данных и инициализация симулятора...")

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

    base_args = SimpleNamespace(
        seed=42, warmup_frac=0.0, ttl_s=3.0, t_hit_us=0.1, t_miss_us=100.0
    )
    base_hr = simulator_body.simulate_one(g, "LRU", cap, base_args)["hit_ratio"]
    print(f"[Oracle] Ёмкость кэша: {cap} стр. Базовый HR (LRU): {base_hr:.4f}")

    eval_cache = {}

    def eval_fn(candidate: dict) -> dict:
        K = int(max(2, min(512, round(float(candidate.get("hint_k", 32))))))
        alpha = float(max(0.0, min(1.0, candidate.get("hybrid_alpha", 0.4))))
        T = float(max(0.1, min(60.0, candidate.get("hint_period_s", 5.0))))
        rrf_k = int(max(10, min(100, round(float(candidate.get("rrf_k", 60))))))
        vote_w = float(max(0.0, min(1.0, candidate.get("vote_w", 0.5))))

        cache_key = (K, T, alpha, rrf_k, vote_w)
        if cache_key in eval_cache:
            return eval_cache[cache_key]

        sim_args = SimpleNamespace(
            seed=42, warmup_frac=0.0, ttl_s=3.0, t_hit_us=0.1, t_miss_us=100.0,
            hint_k=K, hybrid_mode="ensemble", hybrid_alpha=alpha,
            hint_period_s=T, hint_latency_s=0.0, rrf_k=rrf_k, vote_w=vote_w,
        )

        result = simulator_body.simulate_one(g, "H-LRU", cap, sim_args)
        hr = result["hit_ratio"]

        gamma = 0.005
        cost = gamma * (0.05 / max(T, 0.05))
        F = (hr - base_hr) - cost

        metrics = {
            "F": F, "hit_ratio": hr, "base_hr": base_hr, "cost": cost,
            "K": K, "T": T, "alpha": alpha, "rrf_k": rrf_k, "vote_w": vote_w
        }
        eval_cache[cache_key] = metrics
        return metrics

    return eval_fn, cap
#%%
# Агенты

class Agent:
    def __init__(self, name): self.name = name; self.wins = 0; self.tries = 0
    def propose(self, best_known): raise NotImplementedError
    def get_bid(self): return (self.wins + 1) / (self.tries + 2)

# Random - случайная конфигурация

class RandomAgent(Agent):
    def propose(self, best_known):
        c = {}
        for k, rules in SPACE.items():
            if rules["type"] == "int": c[k] = random.randint(rules["min"], rules["max"])
            else: c[k] = random.uniform(rules["min"], rules["max"])
        return {"kind": "proposal", "agent": self.name, "problem": "page-cache-ensemble", "candidate": c, "bid": self.get_bid(), "reason": "random"}

# Local - возмущение лучшего известного решения

class LocalAgent(Agent):
    def propose(self, best_known):
        if best_known is None: return RandomAgent.propose(self, None)
        c = dict(best_known)
        k = random.choice(list(SPACE.keys()))
        rules = SPACE[k]
        delta = (rules["max"] - rules["min"]) * 0.1
        if rules["type"] == "int":
            c[k] = max(rules["min"], min(rules["max"], c[k] + random.randint(-2, 2)))
        else:
            c[k] = max(rules["min"], min(rules["max"], c[k] + random.gauss(0, delta)))
        return {"kind": "proposal", "agent": self.name, "problem": "page-cache-ensemble", "candidate": c, "bid": self.get_bid(), "reason": "local_search"}

# Expert - ручные конфигурации

class ExpertAgent(Agent):
    EXPERT_CONFIGS = [
        {"hint_k": 32, "hint_period_s": 5.0, "hybrid_alpha": 0.4, "rrf_k": 60, "vote_w": 0.6},
        {"hint_k": 64, "hint_period_s": 10.0, "hybrid_alpha": 0.5, "rrf_k": 40, "vote_w": 0.5},
    ]
    def __init__(self, name): super().__init__(name); self.idx = 0
    def propose(self, best_known):
        if self.idx >= len(self.EXPERT_CONFIGS): return None
        c = self.EXPERT_CONFIGS[self.idx]; self.idx += 1
        return {"kind": "proposal", "agent": self.name, "problem": "page-cache-ensemble", "candidate": c, "bid": self.get_bid(), "reason": "expert_knowledge"}

# LLM-агент с автоматическим переключением между Ollama и заглушкой

class LLMAgent(Agent):
    OLLAMA_URL = "http://localhost:11434/api/generate"
    OLLAMA_MODEL = "llama3.1:8b"
    OLLAMA_TIMEOUT = 180

    def __init__(self, name="llm"):
        super().__init__(name)
        self.use_real_llm = self._check_ollama()
        self.real_calls = 0
        self.mock_calls = 0
        self.ollama_errors = 0

        if self.use_real_llm:
            print(f"[LLMAgent] Ollama доступна, использую {self.OLLAMA_MODEL}")
        else:
            print("[LLMAgent] Ollama недоступна, использую заглушку")

    def _check_ollama(self) -> bool:
        try:
            base_url = self.OLLAMA_URL.replace("/api/generate", "")
            response = requests.get(f"{base_url}/api/tags", timeout=5)
            response.raise_for_status()
            models = [m["name"] for m in response.json().get("models", [])]
            return self.OLLAMA_MODEL in models
        except Exception:
            return False

    def _call_llm(self, prompt: str) -> Optional[str]:
        """Вызов Ollama с повторными попытками."""
        for attempt in range(1, 3):  # 2 попытки
            try:
                response = requests.post(
                    self.OLLAMA_URL,
                    json={
                        "model": self.OLLAMA_MODEL,
                        "prompt": prompt,
                        "stream": False,
                        "keep_alive": -1,  # модель не выгружается после запроса
                        "options": {
                            "temperature": 0.7,
                            "seed": 42,
                        },
                    },
                    timeout=self.OLLAMA_TIMEOUT,
                )
                response.raise_for_status()
                return response.json().get("response", "")
            except requests.exceptions.RequestException as e:
                print(f"  Попытка {attempt}/2 не удалась: {type(e).__name__}")
                if attempt < 2:
                    time.sleep(2 ** attempt)
        self.ollama_errors += 1
        return None

    def _build_ollama_prompt(self, best_known) -> str:
        prompt = (
            "Ты — агент в мультиагентной системе оптимизации параметров "
            "гибридной политики кэша страниц ОС.\n\n"
            "Предложи конфигурацию параметров для максимизации Hit Ratio.\n\n"
            "Параметры:\n"
        )
        for param, rules in SPACE.items():
            type_desc = "целое число" if rules["type"] == "int" else "число"
            prompt += f"- {param}: {type_desc} от {rules['min']} до {rules['max']}\n"

        if best_known:
            prompt += f"\nЛучшая известная конфигурация:\n{best_known}\n"
            prompt += "Предложи улучшенную версию.\n"
        else:
            prompt += "\nЭто первый шаг. Предложи разумную начальную конфигурацию.\n"

        prompt += (
            "\nОтветь СТРОГО в формате JSON (без markdown):\n"
            '{\n'
            '  "kind": "proposal",\n'
            f'  "agent": "{self.name}",\n'
            '  "problem": "page-cache-ensemble",\n'
            '  "candidate": {\n'
            '    "hint_k": <целое>,\n'
            '    "hint_period_s": <число>,\n'
            '    "hybrid_alpha": <число>,\n'
            '    "rrf_k": <целое>,\n'
            '    "vote_w": <число>\n'
            '  },\n'
            '  "bid": <число 0-1>,\n'
            '  "reason": "<кратко>"\n'
            '}\n\n'
            "Важно: hint_k и rrf_k должны быть ЦЕЛЫМИ числами.\n"
        )
        return prompt

    def _parse_ollama_response(self, text: str) -> dict:
        start = text.find('{')
        end = text.rfind('}') + 1
        if start < 0 or end <= start:
            raise ValueError("JSON не найден в ответе")

        data = json.loads(text[start:end])

        if "candidate" not in data:
            data = {"candidate": data}

        data.setdefault("kind", "proposal")
        data.setdefault("agent", self.name)
        data.setdefault("problem", "page-cache-ensemble")
        data.setdefault("bid", 0.5)
        data.setdefault("reason", "llm_generated")

        return data

    def _mock_propose(self, best_known):
        if random.random() < 0.2:
            return {
                "kind": "proposal",
                "agent": self.name,
                "problem": "page-cache-ensemble",
                "candidate": {
                    "hint_k": 16.5,
                    "hint_period_s": 5.0,
                    "hybrid_alpha": 0.5,
                    "rrf_k": 60,
                    "vote_w": 1.2
                },
                "bid": 0.9,
                "reason": "llm_hallucination"
            }

        c = {k: random.uniform(v["min"], v["max"]) for k, v in SPACE.items()}
        c["hint_k"] = int(c["hint_k"])
        c["rrf_k"] = int(c["rrf_k"])

        return {
            "kind": "proposal",
            "agent": self.name,
            "problem": "page-cache-ensemble",
            "candidate": c,
            "bid": self.get_bid(),
            "reason": "llm_generation"
        }

    def propose(self, best_known):
        """Генерация предложения: сначала Ollama, потом заглушка."""
        if self.use_real_llm:
            try:
                # 1. Строим промпт
                prompt = self._build_ollama_prompt(best_known)
                # 2. Вызываем правильный метод _call_llm
                response_text = self._call_llm(prompt)

                if response_text is None:
                    raise ValueError("LLM вернула пустой ответ")

                # 3. Парсим ответ
                candidate = self._parse_ollama_response(response_text)
                self.real_calls += 1
                return candidate
            except Exception as e:
                self.ollama_errors += 1
                print(f"[LLMAgent] Ошибка Ollama: {e}, использую заглушку")
                self.use_real_llm = False  # Переключаемся на заглушку

        # Заглушка
        self.mock_calls += 1
        return self._mock_propose(best_known)

    def get_stats(self):
        return {
            "real_calls": self.real_calls,
            "mock_calls": self.mock_calls,
            "ollama_errors": self.ollama_errors,
            "total": self.real_calls + self.mock_calls
        }

# class LLMAgent(Agent):
#     def propose(self, best_known):
#         # Имитация LLM: иногда выдает мусор (для проверки критика)
#         if random.random() < 0.2:
#             return {"kind": "proposal", "agent": self.name, "problem": "page-cache-ensemble",
#                     "candidate": {"hint_k": 16.5, "hint_period_s": 5.0, "hybrid_alpha": 0.5, "rrf_k": 60, "vote_w": 1.2},
#                     "bid": 0.9, "reason": "llm_hallucination"}
#
#         c = {k: random.uniform(v["min"], v["max"]) for k, v in SPACE.items()}
#         c["hint_k"] = int(c["hint_k"]); c["rrf_k"] = int(c["rrf_k"])
#         return {"kind": "proposal", "agent": self.name, "problem": "page-cache-ensemble", "candidate": c, "bid": self.get_bid(), "reason": "llm_generation"}

# Аукционы

# Восходящий аукцион. Возвращает индекс победителя

def auction_english(bids):

    active = [i for i, b in enumerate(bids) if b > 0]
    if not active: return None
    price = 0.0
    while len(active) > 1:
        price += 0.01
        active = [i for i in active if bids[i] >= price]
    return active[0] if active else None

# Закрытая первая цена. Побеждает максимальная ставка

def auction_first_price(bids):

    valid = [i for i, b in enumerate(bids) if b > 0]
    if not valid: return None
    return max(valid, key=lambda i: bids[i])

# Жадный выбор

def auction_greedy(bids):

    valid = [i for i, b in enumerate(bids) if b > 0]
    if not valid: return None
    return max(valid, key=lambda i: bids[i])
#%%
# Цикл аукциона

def run_lab1(budget=30, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    generate_schema_json()

    # Вызываем фабрику, чтобы получить eval_fn и capacity
    eval_fn, capacity = make_real_eval_fn()

    # Передаём в Oracle именно функцию оценки
    oracle = Oracle(eval_fn)

    agents = [
        RandomAgent("random"),
        LocalAgent("local"),
        ExpertAgent("expert"),
        LLMAgent("llm")
    ]

    best_F = -math.inf
    best_config = None
    history = []
    llm_log = []

    step = 0
    oracle_calls = 0

    print(f"\nНачинаем аукцион. Бюджет: {budget} вызовов оракула. Ёмкость кэша: {capacity} стр.")

    while oracle_calls < budget:
        step += 1
        proposals = []
        for agent in agents:
            msg = agent.propose(best_config)
            if msg is None:
                continue

            ok, reason, valid_c = critic(msg)
            if not ok:
                llm_log.append({"step": step, "agent": agent.name, "status": "rejected", "reason": reason})
                continue

            proposals.append((agent, msg, valid_c))

        if not proposals:
            continue

        bids = [msg["bid"] for _, msg, _ in proposals]

        # Чередуем механизмы аукциона
        if step % 3 == 1:
            winner_idx = auction_english(bids)
        elif step % 3 == 2:
            winner_idx = auction_first_price(bids)
        else:
            winner_idx = auction_greedy(bids)

        if winner_idx is None:
            continue

        winning_agent, winning_msg, winning_config = proposals[winner_idx]

        # oracle.evaluate возвращает СЛОВАРЬ метрик
        metrics = oracle.evaluate(winning_config)

        # Извлекаем значения из словаря (с защитой от разных форматов)
        if isinstance(metrics, dict):
            F = metrics["F"]
            hit_ratio = metrics.get("hit_ratio", 0.0)
        else:
            # Если eval_fn возвращает просто число (fallback)
            F = float(metrics)
            hit_ratio = 0.0

        oracle_calls += 1

        winning_agent.tries += 1
        if F > best_F:
            best_F = F
            best_config = winning_config
            winning_agent.wins += 1

        history.append({
            "step": step,
            "agent": winning_agent.name,
            "F": F,
            "best_F": best_F,
            "hr": hit_ratio
        })
        llm_log.append({"step": step, "agent": winning_agent.name, "status": "accepted", "F": F})

        print(f"Шаг {step:2d} (вызов {oracle_calls:2d}) | "
              f"Победил: {winning_agent.name:6} | F={F:+.5f} | HR={hit_ratio:.4f} | Best_F={best_F:+.5f}")

    # Сохранение результатов
    pd.DataFrame(history).to_csv("lab1_history.csv", index=False)
    Path("llm-log.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in llm_log))

    print(f"\n{'='*80}")
    print(f"Готово! Лучший F: {best_F:+.5f}")
    print(f"Лучшая конфигурация: {best_config}")
    print(f"Всего шагов: {step}, реальных вызовов оракула: {oracle_calls}")
    print(f"{'='*80}")

    return history, best_config