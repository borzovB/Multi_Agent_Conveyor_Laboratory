# Multi Agent Conveyor Laboratory

Комплекс лабораторных работ 1–6 по дисциплине «Мультиагентные технологии решения оптимизационных задач».

**Трек:** B (ExAI), тема ВКР «Разработка ОС на Rust и внедрение на уровне пользователя советчика на основе ML по управлению кэшем страниц (page cache)»

**Студент:** Борзов В.С., гр. 1387  
 
| Поле | Значение |
|------|----------|
| Дисциплина | Мультиагентные технологии решения оптимизационных задач |
| Тема | Мультиагентный конвейер оптимизации гибридных политик вытеснения page cache |
| Трек | B (ExAI) – тема ВКР «Разработка ОС на Rust и внедрение на уровне пользователя советчика на основе ML по управлению кэшем страниц (page cache)» |
| Комплекс работ | ЛБ1–ЛБ6 (сквозной конвейер на одних данных, одном оракуле, одном пространстве решений) |
| Студент | Борзов В.С., гр. 1387 |
| Преподаватель | Черкашин Е.А. |
| ВУЗ | СПбГЭТУ «ЛЭТИ» им. В.И. Ульянова (Ленина), кафедра вычислительной техники |
| Год | 2026 |

Суть. Задача оптимизации гибридной политики вытеснения страниц page cache (5 параметров: hint_k, hint_period_s, hybrid_alpha, rrf_k, vote_w) решается мультиагентным конвейером. LLM-агент (llama3.1:8b через локальный Ollama) выступает одним из источников кандидатов наравне с классическими эвристиками. Каждое предложение проходит критика (JSON-контракт + диапазоны) и верификатор-оракул (симулятор кэша, вычисляет целевую функцию F = (HR − base_HR) − γ·FRAC/T). Шесть лабораторных – это шесть способов распределения бюджета оценок между агентами: аукцион -> метаэвристики -> ГА -> рой -> локальный поиск -> гиперэвристика с арбитром.

## Структура проекта

Multi_Agent_Conveyor_Laboratory/
|
+-- .venv/                              # виртуальное окружение Python 3.11.0
+-- .idea/                              # настройки PyCharm
+-- .gitignore
|
+-- check_ollama.ipynb                  # проверка сервера/модели/JSON-формата Ollama
+-- llm.ipynb                           # отладка запросов к LLM
+-- show_versions.ipynb                 # сбор «паспорта эксперимента»
+-- versions_report.txt                 # артефакт: ОС, версии, хеши данных, Ollama
+-- test_llm_log.jsonl                  # демо-журнал формата llm-log.jsonl
|
+-- data_holdout_multi_tenant/          # исходные трассы (combined_test.csv)
+-- out_model_2/                        # артефакты XGBoost (pred_log.npy)
|
+-- ALL_START/                          # рабочая директория конвейера
    |
    +-- data/
    |   +-- trace_nk.csv                # трасса обращений (30 000 событий)
    |   +-- pred_nk.npy                 # предсказания XGBoost
    |
    +-- config.py                       # единый конфиг (CFG) для всех ЛБ
    +-- common_objective.py             # общий оракул, сплиты, summarize()
    +-- simulator_body.py               # ядро симулятора кэша (16 политик)
    |
    +-- multi_agent_pipeline_lb_1.py    # ЛБ1: аукцион (English/First-price/Vickrey)
    +-- multi_agent_pipeline_lb_2.py    # ЛБ2: Tabu Search, Simulated Annealing, Hill Climbing
    +-- multi_agent_pipeline_lb_3.py    # ЛБ3: ГА + LLMGeneAgent + анти-вырождение
    +-- multi_agent_pipeline_lb_4.py    # ЛБ4: рой PSO/ACO/GWO/GSA (трек A + трек B)
    +-- multi_agent_pipeline_lb_5.py    # ЛБ5: ACO-хост + локальный поиск (3×3 схем)
    +-- multi_agent_pipeline_lb_6.py    # ЛБ6: конвейер с арбитром UCB (6 рук-агентов)
    |
    +-- START_ALL.ipynb                 # главный запускатор всех шести ЛБ
    +-- cache_simulator.py.ipynb        # валидация симулятора (§3)
    |
    +-- lab1_out/ … lab6_out/           # артефакты результатов (сводки, графики, журналы)

Роли файлов

| Файл | Роль в конвейере |
|------|------------------|
| config.py | Единый источник параметров: CFG.SPACE (диапазоны 5 параметров), CFG.DEFAULT_GRID (сетка 98 010 точек), бюджеты ЛБ1–ЛБ6, сиды 42–51, FRAC=0.05, GAMMA=0.005, BASE_POLICY=LRU, HYBRID_MODE=ensemble, адрес/модель/таймаут Ollama. Все pipeline-файлы читают только отсюда. |
| common_objective.py | Сквозной оракул: load_splits() (сплит 50/50 по времени, ёмкость 562 стр.), make_objective() (целевая F с общим кэшем _MEMO – одна точка симулируется один раз на весь курс), snap() (привязка к сетке), summarize() (единый формат сводных таблиц для всех ЛБ). |
| simulator_body.py | Ядро симулятора кэша: классические политики (LRU, LFU, FIFO, RR, ARC, 2Q, LIRS), границы (OPT, ML), гибриды H-* с четырьмя режимами (hard / soft_weighted / rank_fusion / ensemble), HintBook (модель доставки подсказок с задержкой), simulate_one(), run_single(), visualize_results(). |
| multi_agent_pipeline_lb_1.py | ЛБ1: аукцион с ротацией механизмов; классы Oracle, RandomAgent, LocalAgent, ExpertAgent, LLMAgent; функция critic() (общая для всех ЛБ); генерация schema.json, critic-log.jsonl, llm-log.jsonl, summary.json. |
| multi_agent_pipeline_lb_2.py | ЛБ2: метаэвристики на генотипах (вектор индексов в co.GRID); tabu_search (tenure 5/10/20), simulated_annealing (T₀∈{10,100,1000}×Δ, α∈{0.90,0.95,0.99}), hill_climb; LLMStartAgent; ограничение окрестности max_n=10. |
| multi_agent_pipeline_lb_3.py | ЛБ3: ГА (pop=60, gens=25, pc=0.9, pm=0.05, элитизм, турнирный отбор); анти-вырождение (stall_patience=8, restart_frac=0.30, pm_boost=3.0, diversity_floor=0.15); LLMGeneAgent с тремя источниками генов grid/blind/llm; пять серий 3B-1…3B-5. |
| multi_agent_pipeline_lb_4.py | ЛБ4: четыре роя в непрерывном пространстве [0,1]^5 (лог-масштабирование дискретных параметров); трек A – тестовые функции (Sphere/Rastrigin/Rosenbrock, d=10, 30 прогонов, selfcheck); трек B – кэш-оракул (pop=30, iters=100, 10 сидов × 4 алгоритма × 2 старта). |
| multi_agent_pipeline_lb_5.py | ЛБ5: ACO-хост (сильнейший метод ЛБ4) + локальный поиск; три спуска (greedy/stochastic/first) × три схемы встраивания (end/every/stagnation); source_gains() – декомпозиция прироста F по источникам (LLM / ACO / LS). |
| multi_agent_pipeline_lb_6.py | ЛБ6: гиперэвристика; 6 рук-агентов (Greedy, Tabu, Anneal, GA, LocalSearch, LLMArm); Arbiter с UCB-политикой (c=1.0, окно 50) и альтернативами (speed, random); Meter с жёстким бюджетом 2000 и chunk=50; протокол protocol.jsonl. |
| START_ALL.ipynb | Главный запускатор: подготовка данных → валидация → ЛБ1 → ЛБ2 → ЛБ3 → ЛБ4 (A+B) → ЛБ5 → ЛБ6 → сводная таблица. |
| cache_simulator.py.ipynb | Отдельный ноутбук валидации: одиночный прогон политик на ускоренной выборке 5 000 событий; в результаты лабораторных не входит. |
| show_versions.ipynb | Паспорт окружения: ОС, CPU, ОЗУ, Python, pip, 9 ключевых библиотек, хеши SHA-256 данных, версия Ollama, полный pip list → versions_report.txt. |
