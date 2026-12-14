# config.py — общая конфигурация всех лабораторных работ (трек B, ExAI)
#
# Соглашение о пометках:
#   [ИСПОЛЬЗУЕТСЯ]    — параметр реально читается pipeline-файлом или запускатором.
#   [НЕ ИСПОЛЬЗУЕТСЯ] — параметр оставлен для соответствия методичке, но текущий
#                       pipeline хардкодит значение в классе; чтобы он заработал,
#                       нужно передать его в конструктор (см. комментарий).
from pathlib import Path
from types import SimpleNamespace

CFG = SimpleNamespace(
    # ========================================================================
    # Ollama [ИСПОЛЬЗУЕТСЯ — LB1, LB3, LB4, LB5, LB6]
    # ========================================================================
    OLLAMA_URL="http://localhost:11434/api/generate",
    OLLAMA_MODEL="llama3.1:8b",
    OLLAMA_TIMEOUT=180,

    EPS=1e-12,                            # [ИСПОЛЬЗУЕТСЯ — LB5, LB6]

    # ========================================================================
    # Бюджеты локального поиска [ИСПОЛЬЗУЕТСЯ — LB5]
    # descend_stochastic / descend_first читают их как дефолты аргументов.
    # Без них LB5 падает с AttributeError при импорте.
    # ========================================================================
    STOCH_BUDGET=500,                     # §12: max_checks descend_stochastic
    FIRST_BUDGET=2000,                    # §12: max_checks descend_first

    # ========================================================================
    # Пространство параметров [ИСПОЛЬЗУЕТСЯ — все лабы]
    # ========================================================================
    SPACE={
        "hint_k":        {"type": "int",   "min": 2,    "max": 512},
        "hint_period_s": {"type": "float", "min": 0.1,  "max": 60.0},
        "hybrid_alpha":  {"type": "float", "min": 0.0,  "max": 1.0},
        "rrf_k":         {"type": "int",   "min": 10,   "max": 100},
        "vote_w":        {"type": "float", "min": 0.0,  "max": 1.0},
    },

    PROBLEM_NAME="page-cache-ensemble",   # [ИСПОЛЬЗУЕТСЯ — LB5, LB6 critic]

    # Сетка параметров [ИСПОЛЬЗУЕТСЯ — LB1, LB2, LB3, LB4, LB5, LB6]
    DEFAULT_GRID={
        "hint_k":        [2, 4, 8, 16, 32, 64, 128, 256, 512],
        "hint_period_s": [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
        "hybrid_alpha":  [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "rrf_k":         [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "vote_w":        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    },

    # Данные [ИСПОЛЬЗУЕТСЯ — common_objective.load_splits()]
    TRACE_PATH="./data/trace_nk.csv",
    PRED_PATH="./data/pred_nk.npy",
    BASE_POLICY="LRU",                    # [ИСПОЛЬЗУЕТСЯ]
    HYBRID_MODE="ensemble",              # [ИСПОЛЬЗУЕТСЯ]
    FRAC=0.05,                           # [ИСПОЛЬЗУЕТСЯ]
    GAMMA=0.005,                         # [ИСПОЛЬЗУЕТСЯ]

    # ========================================================================
    # ЛАБОРАТОРНАЯ 1: Аукцион (§8)
    # ========================================================================
    DEFAULT_SEEDS_LB1=tuple(range(42, 52)),  # 10 сидов
    DEFAULT_BUDGET_LB1=100,                  # [ИСПОЛЬЗУЕТСЯ] уникальных оценок на прогон

    # ========================================================================
    # ЛАБОРАТОРНАЯ 2: Tabu и отжиг (§9)
    # ========================================================================
    DEFAULT_SEEDS_LB2=tuple(range(42, 52)),
    DEFAULT_ITERS_LB2=10000,                 # §9.4: 10 000 итераций
    DEFAULT_TENURES=(5, 10, 20),             # §9.4: длина табу k
    DEFAULT_T0_MULTS=(10, 100, 1000),        # §9.4: T0 ∈ {10,100,1000}×Δ
    DEFAULT_ALPHAS=(0.90, 0.95, 0.99),       # §9.4: α
    DEFAULT_BUDGET_LB2=500,                  # [ИСПОЛЬЗУЕТСЯ — main_lab2] было 100 → поднимаем: BudgetExhausted после ~10 итераций
    DEFAULT_MAX_NEIGHBORS_LB2=10,            # [ИСПОЛЬЗУЕТСЯ — main_lab2] ограничение окрестности (после FIX-7)

    # ========================================================================
    # ЛАБОРАТОРНАЯ 3: Генетический алгоритм (§10)
    # ========================================================================
    DEFAULT_SEEDS_LB3=tuple(range(42, 52)),
    DEFAULT_RUNS_LB3=5,                      # [НЕ ИСПОЛЬЗУЕТСЯ] дубль: runs=len(DEFAULT_SEEDS_LB3) в запускателе
    DEFAULT_GENS_LB3=25,                     # рабочий прогон ЛБ3: все сиды сошлись на поколениях 7–23
    DEFAULT_POP_LB3=60,
    DEFAULT_N_VALUES_LB3=9,                  # 9 = полная сетка на ген (98010 точек), как в выполненном прогоне
    DEFAULT_BUDGET_LB3=500,                  # [ИСПОЛЬЗУЕТСЯ] было 100 → поднимаем: pop=60 + gens=50 требует ~3000, budget=500 даст ~8 поколений до лимита
    DEFAULT_STALL_PATIENCE_LB3=8,
    DEFAULT_RESTART_FRAC_LB3=0.30,
    DEFAULT_DIVERSITY_FLOOR_LB3=0.15,
    DEFAULT_PM_BOOST_LB3=3.0,
    DEFAULT_MAX_STALL_RESTARTS_LB3=3,
    EXPERIMENTS_LB3=["3B-1", "3B-2", "3B-3", "3B-4", "3B-5"],

    # ========================================================================
    # ЛАБОРАТОРНАЯ 4: Роевые алгоритмы (§11) — PSO/ACO/GWO/GSA
    # ========================================================================
    # Трек A — тестовые функции (Sphere/Rastrigin/Rosenbrock)
    DEFAULT_SEEDS_LB4_TESTS=tuple(range(1000, 1030)),
    DEFAULT_RUNS_LB4_TESTS=30,
    DEFAULT_POP_LB4=30,                      # [ИСПОЛЬЗУЕТСЯ — run_lb4]
    DEFAULT_ITERS_TESTS=10000,
    DEFAULT_DIM_TESTS=10,
    DEFAULT_LB4_THRESHOLD=1e-4,              # порог «успеха» на тестовых
    # Трек B — реальный оракул кэша (через common_objective)
    DEFAULT_SEEDS_LB4_TRACK=tuple(range(42, 52)),  # [ИСПОЛЬЗУЕТСЯ — run_lb4] 10 сидов, общие с LB1/2/3/5/6 для парного сравнения
    DEFAULT_RUNS_LB4_TRACK=10,               # [ИСПОЛЬЗУЕТСЯ]
    DEFAULT_ITERS_TRACK=100,                 # [ИСПОЛЬЗУЕТСЯ]
    DEFAULT_LB4_N_LLM_START=10,              # [ИСПОЛЬЗУЕТСЯ — run_lb4] LLM-стартовых точек на сид
    DEFAULT_LB4_LLM_SAMPLES=3,               # [ИСПОЛЬЗУЕТСЯ — run_lb4] LLM-вызовов на сид
    DEFAULT_LB4_WARMUP_POINTS=400,           # ограничение прогрева сетки (из 98010)
    DEFAULT_LB4_ALGOS=("PSO", "ACO", "GWO", "GSA"),  # [ИСПОЛЬЗУЕТСЯ — run_lb4]
    # NOTE: DEFAULT_BUDGET_LB4 не нужен — BatchOracle в LB4 не имеет бюджета,
    #       рой делает pop*iters = 30*100 = 3000 оценок на прогон через общий кэш _MEMO.

    # --- Параметры роя [НЕ ИСПОЛЬЗУЕТСЯ — хардкод в классах LB4] ---
    # Чтобы они заработали, нужно в multi_agent_pipeline_lb_4.py читать их в __init__
    # классов PSO/ACO/GWO (сейчас там дефолты c1=2.0, w0=0.9, rho=0.1, levels=50 ...).
    # Оставлены для соответствия методичке §11.4.
    PSO_W_START=0.9,
    PSO_W_END=0.4,
    PSO_C1=2.0,
    PSO_C2=2.0,
    PSO_VMAX_FRAC=0.2,
    ACO_LEVELS=50,
    ACO_RHO=0.1,
    ACO_ALPHA=1.0,
    ACO_BETA=2.0,
    GWO_A_START=2.0,
    GWO_A_END=0.0,
    TEST_FUNCTIONS=["sphere", "rastrigin", "rosenbrock"],
    TEST_DIM=10,
    TEST_LB=-5.12,
    TEST_UB=5.12,

    # ========================================================================
    # ЛАБОРАТОРНАЯ 5: Локальный поиск в гибридных подходах (§12)
    # ГА-хост + встраивание LS (greedy/stochastic/first) × (none/end/every/stagnation)
    # ========================================================================
    DEFAULT_SEEDS_LB5=tuple(range(42, 52)),  # [ИСПОЛЬЗУЕТСЯ — run_lb5]
    DEFAULT_RUNS_LB5=10,                    # [ИСПОЛЬЗУЕТСЯ]
    DEFAULT_GENS_LB5=100,                   # [ИСПОЛЬЗУЕТСЯ]
    DEFAULT_POP_LB5=15,                     # [ИСПОЛЬЗУЕТСЯ]
    DEFAULT_LB5_LLM_SAMPLES=2,              # [ИСПОЛЬЗУЕТСЯ — run_lb5]
    DEFAULT_LB5_LLM_N_PER_GENE=3,           # значений на ген от LLM
    DEFAULT_LB5_LS_EVERY=5,                 # встраивание LS каждые N поколений (mode=every)
    DEFAULT_LB5_STAGN_GENS=5,               # порог стагнации для mode=stagnation
    DEFAULT_LB5_LS_TOP=1,                   # сколько топ-особей уточнять LS
    DEFAULT_LB5_PART="both",                # [ИСПОЛЬЗУЕТСЯ — run_lb5] "A" / "B" / "both"
    # NOTE: DEFAULT_BUDGET_LB5 не нужен — BatchOracle в LB5 не имеет бюджета.

    # --- Параметры LS [НЕ ИСПОЛЬЗУЕТСЯ — хардкод в LB5 CONFIGS] ---
    # LB5 использует внутренний CONFIGS = [("none","-")] + [(m,d) for m in
    # ("end","every","stagnation") for d in ("greedy","stochastic","first")].
    # Чтобы LOCAL_SEARCH_SCHEMES заработал, нужно править pipeline.
    DEFAULT_LOCAL_SEARCH_INTERVAL=100,
    LOCAL_SEARCH_SCHEMES=["end_only", "every_100", "on_stagnation"],

    # ========================================================================
    # ЛАБОРАТОРНАЯ 6: Гиперэвристика / мультиагентный конвейер с арбитром (§13)
    # ========================================================================
    DEFAULT_SEEDS_LB6=tuple(range(42, 52)),  # [ИСПОЛЬЗУЕТСЯ — run_lb6]
    DEFAULT_BUDGET_LB6=20000,                 # [ИСПОЛЬЗУЕТСЯ] общий бюджет оценок на конвейер
    DEFAULT_CHUNK_LB6=50,                    # [ИСПОЛЬЗУЕТСЯ] оценок на один шаг арбитра
    DEFAULT_LLM_MAX_CALLS_LB6=10,            # [ИСПОЛЬЗУЕТСЯ]
    DEFAULT_LB6_MODE="ucb",                  # режим арбитра: ucb/speed/random
    DEFAULT_LB6_PIPELINES=("conveyor_ucb", "conveyor_speed",
                           "classical_ucb", "classical_random"),

    # --- Параметры конвейера [НЕ ИСПОЛЬЗУЕТСЯ — хардкод в LB6] ---
    # LB6 хардкодит _classical(meter, genes, seed, T0) список рук и pipelines в run_lab6.
    HEURISTICS_POOL=["greedy", "tabu", "annealing", "ga", "local_search"],
    ARBITER_MODES=["ucb", "speed", "random"],

    # ========================================================================
    # Выходные директории [ИСПОЛЬЗУЕТСЯ — все запускаторы]
    # ========================================================================
    OUT_DIR_1=Path("lab1_out"),
    OUT_DIR_2=Path("lab2_out"),
    OUT_DIR_3=Path("lab3_out"),
    OUT_DIR_4=Path("lab4_out"),
    OUT_DIR_5=Path("lab5_out"),
    OUT_DIR_6=Path("lab6_out"),
)