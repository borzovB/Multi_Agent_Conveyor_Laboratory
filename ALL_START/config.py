from pathlib import Path
from types import SimpleNamespace

CFG = SimpleNamespace(
    # Ollama
    OLLAMA_URL="http://localhost:11434/api/generate",
    OLLAMA_MODEL="llama3.1:8b",
    OLLAMA_TIMEOUT=180,

    EPS=1e-12,

    STOCH_BUDGET=500,
    FIRST_BUDGET=2000,

    SPACE={
        "hint_k": {"type": "int", "min": 2, "max": 512},
        "hint_period_s": {"type": "float", "min": 0.1, "max": 60.0},
        "hybrid_alpha": {"type": "float", "min": 0.0, "max": 1.0},
        "rrf_k": {"type": "int", "min": 10, "max": 100},
        "vote_w": {"type": "float", "min": 0.0, "max": 1.0},
    },

    PROBLEM_NAME="page-cache-ensemble",

    # Сетка для ЛБ1 и ЛБ2 (одна и та же). Значения внутри SPACE.
    # Экспертные конфигурации ЛБ1 входят в сетку: hint_k 32/128, hint_period_s 5.0/60.0,
    # hybrid_alpha 0.5, rrf_k 60/10, vote_w 0.5.
    DEFAULT_GRID={
        "hint_k": [2, 4, 8, 16, 32, 64, 128, 256, 512],
        "hint_period_s": [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
        "hybrid_alpha": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "rrf_k": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "vote_w": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    },

    TRACE_PATH="./data/trace_nk.csv",
    PRED_PATH="./data/pred_nk.npy",

    BASE_POLICY="LRU",
    HYBRID_MODE="ensemble",
    FRAC=0.05,
    GAMMA=0.005,

    # Лабораторная 1
    DEFAULT_SEEDS_LB1=tuple(range(42, 52)),
    DEFAULT_BUDGET_LB1=50,

    # Лабораторная 2
    DEFAULT_SEEDS_LB2=tuple(range(42, 52)),
    DEFAULT_RUNS_LB2=10,
    DEFAULT_ITERS_LB2=10000,
    DEFAULT_TENURES=(5, 10, 20),
    DEFAULT_T0_MULTS=(10, 100, 1000),
    DEFAULT_ALPHAS=(0.90, 0.95, 0.99),

    # Лабораторная 3
    DEFAULT_SEEDS_LB3=(42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52),
    DEFAULT_RUNS_LB3=5,
    DEFAULT_GENS_LB3=50,
    DEFAULT_POP_LB3=60,
    DEFAULT_N_VALUES_LB3=3,
    EXPERIMENTS_LB3=["3B-1", "3B-2", "3B-3", "3B-4", "3B-5"],

    # Лабораторная 4
    DEFAULT_SEEDS_LB4_TESTS=tuple(range(1000, 1030)),
    DEFAULT_SEEDS_LB4_TRACK=tuple(range(2000, 2010)),
    DEFAULT_RUNS_LB4_TESTS=30,
    DEFAULT_RUNS_LB4_TRACK=10,
    DEFAULT_POP_LB4=30,
    DEFAULT_ITERS_TESTS=10000,
    DEFAULT_ITERS_TRACK=100,

    # Лабораторная 5
    DEFAULT_SEEDS_LB5=tuple(range(42, 52)),
    DEFAULT_RUNS_LB5=10,
    DEFAULT_GENS_LB5=100,
    DEFAULT_POP_LB5=15,

    # Лабораторная 6
    DEFAULT_SEEDS_LB6=tuple(range(42, 52)),
    DEFAULT_BUDGET_LB6=2000,
    DEFAULT_CHUNK=50,
    DEFAULT_LLM_MAX_CALLS=10,

    OUT_DIR_1=Path("lab1_out"),
    OUT_DIR_2=Path("lab2_out"),
    OUT_DIR_3=Path("lab3_out"),
    OUT_DIR_4=Path("lab4_out"),
    OUT_DIR_5=Path("lab5_out"),
    OUT_DIR_6=Path("lab6_out"),
)