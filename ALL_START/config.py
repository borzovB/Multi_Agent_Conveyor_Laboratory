# config.py — общая конфигурация всех лабораторных работ (трек B, ExAI)
#
# После чистки v2 в файле только ключи, реально читаемые кодом:
# pipeline-файлами или запускатором START_ALL.ipynb (проверено сканом CFG.* и
# getattr(CFG, "...") по всем модулям и ячейкам ноутбука). Значения роя/LS/конвейера,
# захардкоженные в классах LB4/LB5/LB6, из конфига удалены: единственный источник - код
from pathlib import Path
from types import SimpleNamespace

CFG = SimpleNamespace(
    # Ollama [ИСПОЛЬЗУЕТСЯ — LB1–LB6]
    OLLAMA_URL="http://localhost:11434/api/generate",
    OLLAMA_MODEL="llama3.1:8b",
    OLLAMA_TIMEOUT=180,

    EPS=1e-12,

    # Бюджеты локального поиска [ИСПОЛЬЗУЕТСЯ — LB5]
    # descend_stochastic / descend_first читают их как дефолты аргументов.
    # Без них LB5 падает с AttributeError при импорте.

    STOCH_BUDGET=100,                     # max_checks descend_stochastic
    FIRST_BUDGET=1000,                    # max_checks descend_first

    # Пространство параметров

    SPACE={
        "hint_k":        {"type": "int",   "min": 2,    "max": 512},
        "hint_period_s": {"type": "float", "min": 0.1,  "max": 60.0},
        "hybrid_alpha":  {"type": "float", "min": 0.0,  "max": 1.0},
        "rrf_k":         {"type": "int",   "min": 10,   "max": 100},
        "vote_w":        {"type": "float", "min": 0.0,  "max": 1.0},
    },

    PROBLEM_NAME="page-cache-ensemble",

    # Сетка параметров
    DEFAULT_GRID={
        "hint_k":        [2, 4, 8, 16, 32, 64, 128, 256, 512],
        "hint_period_s": [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
        "hybrid_alpha":  [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "rrf_k":         [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "vote_w":        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    },

    # Данные
    TRACE_PATH="./data/trace_nk.csv",
    PRED_PATH="./data/pred_nk.npy",
    BASE_POLICY="LRU",
    HYBRID_MODE="ensemble",
    FRAC=0.05,
    GAMMA=0.005,

    # ЛАБОРАТОРНАЯ 1: Аукцион

    DEFAULT_SEEDS_LB1=tuple(range(42, 52)),  # 10 сидов
    DEFAULT_BUDGET_LB1=100,                  # [ИСПОЛЬЗУЕТСЯ] уникальных оценок на прогон

    # ЛАБОРАТОРНАЯ 2: Tabu и отжиг

    DEFAULT_SEEDS_LB2=tuple(range(42, 52)),
    DEFAULT_ITERS_LB2=10000,
    DEFAULT_TENURES=(5, 10, 20),
    DEFAULT_T0_MULTS=(10, 100, 1000),
    DEFAULT_ALPHAS=(0.90, 0.95, 0.99),
    DEFAULT_BUDGET_LB2=100,
    DEFAULT_MAX_NEIGHBORS_LB2=10,

    # ЛАБОРАТОРНАЯ 3: Генетический алгоритм (§10)

    DEFAULT_SEEDS_LB3=tuple(range(42, 52)),
    DEFAULT_GENS_LB3=25,                     # рабочий прогон ЛБ3: все сиды сошлись на поколениях 7–23
    DEFAULT_POP_LB3=60,
    DEFAULT_N_VALUES_LB3=9,                  # 9 = полная сетка на ген (98010 точек), как в выполненном прогоне
    DEFAULT_BUDGET_LB3=500,
    DEFAULT_STALL_PATIENCE_LB3=8,
    DEFAULT_RESTART_FRAC_LB3=0.30,
    DEFAULT_DIVERSITY_FLOOR_LB3=0.15,
    DEFAULT_PM_BOOST_LB3=3.0,
    DEFAULT_MAX_STALL_RESTARTS_LB3=3,
    EXPERIMENTS_LB3=["3B-1", "3B-2", "3B-3", "3B-4", "3B-5"],

    # ЛАБОРАТОРНАЯ 4: Роевые алгоритмы (§11) — PSO/ACO/GWO/GSA

    DEFAULT_POP_LB4=30,
    # Трек A — тестовые функции: run_tests() в lb_4, запуск из ноутбука
    DEFAULT_SEEDS_LB4_TESTS=1000,            # базовый сид: seed = base + r
    DEFAULT_RUNS_LB4_TESTS=30,              # 30 прогонов на пару
    DEFAULT_ITERS_TESTS=10000,              # 10 000 итераций
    DEFAULT_DIM_TESTS=10,                   # размерность d=10
    DEFAULT_LB4_THRESHOLD=1e-4,
    DEFAULT_LB4_TEST_ALGOS=("PSO", "ACO", "GWO", "GSA"),
    DEFAULT_LB4_WARMUP_POINTS=400,
    # Трек B - реальный оракул кэша (через common_objective)
    DEFAULT_SEEDS_LB4_TRACK=tuple(range(42, 52)),
    DEFAULT_RUNS_LB4_TRACK=10,
    DEFAULT_ITERS_TRACK=100,
    DEFAULT_LB4_N_LLM_START=10,              # [ИСПОЛЬЗУЕТСЯ - run_lb4] LLM-стартовых точек на сид
    DEFAULT_LB4_LLM_SAMPLES=3,               # [ИСПОЛЬЗУЕТСЯ - run_lb4] LLM-вызовов на сид
    DEFAULT_LB4_ALGOS=("PSO", "ACO", "GWO", "GSA"),  # [ИСПОЛЬЗУЕТСЯ - run_lb4]
    # NOTE: DEFAULT_BUDGET_LB4 не нужен - BatchOracle в LB4 не имеет бюджета,
    #       рой делает pop*iters = 30*100 = 3000 оценок на прогон через общий кэш _MEMO.

    # ЛАБОРАТОРНАЯ 5: Локальный поиск в гибридных подходах (§12)
    #   Часть A: ACO-хост (pop=15, gens=100, сильнейший метод ЛБ4) со случайным стартом;
    #   Часть B: LLM-старт / классический ACO / LS-уточнение

    DEFAULT_SEEDS_LB5=tuple(range(42, 52)),
    DEFAULT_RUNS_LB5=10,
    DEFAULT_GENS_LB5=100,
    DEFAULT_POP_LB5=15,
    DEFAULT_LB5_LLM_SAMPLES=2,
    DEFAULT_LB5_PART="both",

    # ЛАБОРАТОРНАЯ 6: Гиперэвристика / мультиагентный конвейер с арбитром

    DEFAULT_SEEDS_LB6=tuple(range(42, 52)),
    DEFAULT_BUDGET_LB6=2000,                 # [ИСПОЛЬЗУЕТСЯ] общий бюджет оценок на конвейер
    DEFAULT_CHUNK_LB6=50,                    # [ИСПОЛЬЗУЕТСЯ] оценок на один шаг арбитра
    DEFAULT_LLM_MAX_CALLS_LB6=10,            # [ИСПОЛЬЗУЕТСЯ]

    # Выходные директории [ИСПОЛЬЗУЕТСЯ — все запускаторы]

    OUT_DIR_1=Path("lab1_out"),
    OUT_DIR_2=Path("lab2_out"),
    OUT_DIR_3=Path("lab3_out"),
    OUT_DIR_4=Path("lab4_out"),
    OUT_DIR_5=Path("lab5_out"),
    OUT_DIR_6=Path("lab6_out"),
)