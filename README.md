Описание лабораторной работы
Паспорт лабораторной работы
ОТЧЕТ В КОРНЕВОЙ ПАПКЕ ПРОЕКТА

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

Структура проекта

Multi_Agent_Conveyor_Laboratory/          - корень репозитория
|
|--- .venv/                                - виртуальное окружение Python 3.11.0
|--- .idea/                                - настройки PyCharm
|--- .gitignore
|
|   # -- инфраструктурные утилиты --
|--- check_ollama.ipynb        (9 КБ)      - проверка сервера/модели/JSON-формата Ollama
|--- llm.ipynb                 (22 КБ)     - отладка запросов к LLM
|--- show_versions.ipynb       (17 КБ)     - сбор «паспорта эксперимента» -> versions_report.txt
|--- versions_report.txt       (5 КБ)      - артефакт: ОС, версии, хеши данных, Ollama
|--- test_llm_log.jsonl        (3 КБ)      - демо-журнал формата llm-log.jsonl
|
|--- data_holdout_multi_tenant/            - исходные трассы (combined_test.csv)
|--- out_model_2/                          - артефакты XGBoost (pred_log.npy)
|
*--- ALL_START/                            * рабочая директория конвейера
    |
    |   # -- сквозные данные (30 000 событий) --
    |--- data/
    |   |--- trace_nk.csv                  - трасса обращений   (SHA-256: 36c841ae…)
    |   |--- pred_nk.npy                   - предсказания XGBoost (SHA-256: 01291baf…)
    |
    |   # -- общая инфраструктура (единый источник правды) --
    |--- config.py               (10 КБ)   - CFG: SPACE, GRID, бюджеты, сиды, Ollama, FRAC/GAMMA
    |--- common_objective.py     (5 КБ)    - load_splits, make_objective, snap, summarize, _MEMO
    |--- simulator_body.py       (53 КБ)   - ядро симулятора: политики, гибриды H-*, run_single
    |
    |   # -- шесть лабораторных (сквозной конвейер) --
    |--- multi_agent_pipeline_lb_1.py (21 КБ) - ЛБ1: аукцион (English/First-price/Vickrey)
    |--- multi_agent_pipeline_lb_2.py (21 КБ) - ЛБ2: Tabu Search, Simulated Annealing, Hill Climbing
    |--- multi_agent_pipeline_lb_3.py (34 КБ) - ЛБ3: ГА + LLMGeneAgent + анти-вырождение
    |--- multi_agent_pipeline_lb_4.py (32 КБ) - ЛБ4: рой PSO/ACO/GWO/GSA (трек A + трек B)
    |--- multi_agent_pipeline_lb_5.py (40 КБ) - ЛБ5: ACO-хост + локальный поиск (3×3 схем)
    |--- multi_agent_pipeline_lb_6.py (34 КБ) - ЛБ6: конвейер с арбитром UCB (6 рук-агентов)
    |
    |   # -- запускаторы --
    |--- START_ALL.ipynb       (3749 КБ)   * главный ноутбук: прогон всех шести ЛБ
    |--- cache_simulator.py.ipynb (272 КБ) - отдельный ноутбук: валидация симулятора (§3)
    |
    |   # -- артефакты результатов (сводки, графики, журналы) --
    |--- lab1_out/ … lab6_out/         
    |                                        
    |--- data_holdout_multi_tenant/        - копия исходников для ALL_START
    *--- out_model_2/                      - копия артефактов модели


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
