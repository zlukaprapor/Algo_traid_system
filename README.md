# Gerchik Signal Engine — статус реалізації
Реалізовано за порядком розробки з ТЗ (п. 10, кроки 1–12 — усі модулі):

## ✅ Готово

- **Модуль 0** — `config/settings.yaml` + `config/symbol_configs.py`:
  завантаження, валідація обов'язкових секцій, `SymbolConfig.price_delta()`
  (переведення пункти→ціна, п. 19.1), `risk_param()` з символьним override.
- **Модуль 0.5** — `state/store.py`: SQLite WAL, Singleton-writer,
  усі 6 таблиць з п. 19.2, `transaction()` (BEGIN IMMEDIATE, п. 19.3)
  для критичних секцій ліміт-перевірки.
- **Модуль 1** — `data/loader.py` (парсинг CSV, `bar_time_raw` наскрізь без
  конвертації — п. 1.2, дедуп по bar_time, fail-fast на розбіжність
  `digits` — п. 19.1, валідація OHLC) + `data/watcher.py` (debounce на
  mtime, обробка частково записаного файлу — п. 19.5).
- **Модуль 2** `levels/level_engine.py` — ідентифікація рівнів на H1
  (кластеризація дотиків, п. 11.1.1), паранормальні бари (11.1.2), σ(L)
  (11.1.3, лінійна формула з `strength_weights`), offline-побудова
  (`build_levels_offline`) + інкрементальне оновлення на новий H1-бар
  (`update_on_new_h1_bar`, п. 19.4 — лише дотик/паранормальність до вже
  існуючих рівнів, без повного рескану), пруннінг за віком і кількістю
  (п. 11.1.4/17, метод `StateStore.trim_excess_active_levels` доданий).
  `record_false_breakout()` — точка інтеграції з майбутнім Модулем 3
  (FB(L) рахується там, відображається тут у σ(L)).
- **utils/pipeline_log.py** — спільний JSONL-логер (п. 6.1), формат
  рівно як у ТЗ; усі модулі 2..10 писатимуть через нього.
- **Модулі 3–4** `signals/pattern_classifier.py` + `signals/confirmation.py`:
  - `compute_approach_bias()` — squeeze/leveling/high-bars (11.2)
  - `classify_pattern()` — breakout/rebound/false_breakout_{1,2,n}bar
    (11.3.1–11.3.5), з явним [Інженерним рішенням] щодо формального
    перетину breakout/false_breakout_nbar: не фіналізуємо breakout, поки
    в наявних барах видно подальше утримання за рівнем — за пріоритетом
    11.3.6.2 false_breakout надійніший. Якщо барів для перевірки ще
    немає — рішення відкладається (`None`, чекаємо новий бар), а не
    вгадується наперед.
  - Прогрес БСУ→БПУ1→БПУ2 (11.3.2) — персистентний через
    `state/store.py`; сама атака (бар i) вже є БСУ (не окремий
    збережений стан), перший злам моделі одразу просуває БПУ1, після
    БПУ2 без розвороту — скидання.
  - `resolve_tie_break()` / `classify_with_tie_break()` — 11.3.6 (за
    σ(L), потім за надійністю типу сигналу, інакше — відхилення обох)
  - `confirm_signal()` — 11.4, вікно підтвердження імпульсом; `compute_adr()`
    — агрегація H1→D1 діапазонів за `ADR_PERIOD_DAYS` днів СТРОГО до
    моменту сигналу (без lookahead у майбутнє)
- **Модуль 5** `decision/entry_planner.py` — `P_entry = L` (11.5), пошук
  `TP` серед активних рівнів **протилежного типу** в напрямку угоди, з
  ітерацією до наступного рівня, якщо RR<3 (потребує δ_SL з Модуля 6 —
  порядок викликів у пайплайні: entry→stop→TP-пошук→RR-фільтр, навіть
  попри номери модулів 5/6 у таблиці ТЗ).
- **Модуль 6** `decision/stop_engine.py` — розрахунковий і технічний
  стоп (11.7.1–11.7.3, `k_sl`/буфер — середина діапазону з ТЗ),
  вибір фінального SL, RR-фільтр (11.7.4, жорсткий, без винятків),
  ATR-фільтр придатності інструменту (`atr_daily >= 5·δ_SL`) і
  gas-tank фільтр запасу ходу (11.6) з `is_new_local_extreme()`.
- **Модуль 7** `decision/trade_lifecycle.py` — дедлайн угоди за
  `max_bars_open` (M15); сам форс-вихід по дедлайну — відповідальність
  майбутнього бектест-виконавця/EA, тут лише арифметика дедлайну.
- Тести (`tests/`, 71 тест, усі проходять): додав `test_stop_engine.py`,
  `test_entry_planner.py`, `test_trade_lifecycle.py` — включно з
  ітерацією TP-рівнів при недостатньому RR, дзеркаленням long/short,
  переходом technical↔calculated стопа, gas-tank з новим екстремумом.
- **Модуль 8** `scoring/probability.py` — rule-based `ml_probability` і `τ`
  (11.10), без ML: зважена сума 4 нормалізованих компонент (σ(L),
  impulse_strength, узгодженість approach_bias з фактичним сигналом,
  RR-бонус), ваги з `scoring.weights` у сумі 1.0; `τ = 1/(1+σ(L))`.
- **Модуль 9** `decision/trade_manager.py` — денний ризик-бюджет (11.8,
  `ρ_day` = середина [1%,3%], поділ на `trades_per_day`), стоп після
  `max_consecutive_losses` збитків поспіль, персистентно через
  `state/store.py`.
- **Модуль 9.5** `decision/portfolio_risk.py` — кореляційний ліміт
  ризику між символами (11.9): знакова сума `direction·risk_pct` по
  групі (`usd_group`/`jpy_group`), а не сума модулів — різнонапрямлені
  позиції частково хеджують одна одну.
- **Модуль 10** `decision/decision_engine.py` + `execution/broker.py` + `execution/position_tracker.py` — фінальний
  AND-гейт (RR/confirmed/gas_tank/daily_limit/portfolio_limit/session,
  11.11; gas_tank лише для `breakout`), атомарний запис `_order.csv`
  (tmp+rename) у точному форматі контракту з п. 4 (10 колонок), читання
  `_status.json` і звірка виконання з таймаутом (п. 4.1: executed /
  presumed_rejected_by_ea / pending).
- **Модуль 12** `filters/session_filter.py` — сесійний блок-фільтр
  (`sessions.<symbol>.block_windows`, час брокера, підтримка вікон
  через північ, напр. GBPJPY 21:00–01:00).
- Тести на Модулі 8-10/12 (`tests/`, разом 117 тестів, усі проходять):
  `test_probability.py`, `test_trade_manager.py`, `test_portfolio_risk.py`,
  `test_decision_engine.py`, `test_broker.py`, `test_session_filter.py`
  — AND-гейт по кожній умові окремо, атомарність запису ордера, усі три
  гілки звірки виконання, межі сесійного вікна.

Запуск тестів:
```bash
pip install -r requirements.txt
pytest -q
```

Інженерні рішення в цих трьох модулях, явно позначені й калібровані
через конфіг (не хардкод): `risk.sl_tech_offset_points=1.5` (середина
діапазону 1-2 пункти, 11.7.2), `risk.gas_tank_local_extreme_lookback_bars=20`
("новий локальний екстремум", 11.6, формули в ТЗ немає),
`trade_lifecycle.max_bars_open=20` (~5 год на M15, ТЗ лише називає
параметр, не значення). "Протилежний рівень" (11.5) витлумачено як
рівень **іншого типу** відносно вхідного сигналу — задокументовано
в docstring entry_planner.py з обґрунтуванням.

Інженерні рішення, зафіксовані в коді level_engine.py і явно позначені
як такі, що підлягають каліброванню на бектесті (п. 13.2):
`AVG_BAR_SIZE_WINDOW=20`, `HISTORICAL_REPEAT_SPAN_DAYS=180`,
`MIRROR_TOLERANCE_EPS_MULT=2.0` — у ТЗ ці константи не задані явно.

- **Модуль 11** `backtest/engine.py` — прогін модулів 1-10 на повній
  історії без дублювання логіки: `execution/broker.py` підмінено
  прямою симуляцією результату угоди по вже відомих майбутніх M15-барах
  (SL/TP/`trade_lifecycle`-таймаут; при одночасному зачепленні SL і TP
  в межах бару — песимістичне припущення "SL першим", немає тік-даних
  щоб знати порядок). Рівні (Модуль 2) оновлюються СУВОРО по мірі
  проходження H1-барів, не наперед — офлайн-пакетність тут лише про
  доступність усього масиву барів одразу, а не про lookahead у
  прийнятті рішень.

  **Важлива знахідка при побудові інтеграційних тестів**:
  `classify_pattern` (Модуль 3) викликається для КОЖНОГО активного
  рівня на КОЖНОМУ M15-барі без фільтра "рівень поруч із ціною" —
  формули 11.3.2/11.3.3 буквально це дозволяють (наприклад,
  "H_i ≤ L+ε" тривіально істинне, коли ціна просто ЗНАХОДИТЬСЯ нижче
  віддаленого resistance, не обов'язково торкається його). У прогоні
  на реальній історії з десятками активних рівнів на символ це означає:
  (а) кандидати генеруються й для рівнів за сотні/тисячі пунктів від
  поточної ціни — `entry_price=L` в такому разі буде далеко від
  реального ринку, і саме на це в контракті EA (п. 4) є явний захист
  (`InpMaxEntryDriftPoints`, EA відхилить застарілий/нереалістичний
  наказ); (б) це й вартість O(барів × активних рівнів) для
  `classify_pattern`, що варто мати на увазі для швидкості реального
  прогону. Тестовий сценарій це підтвердив напряму: фонові H1-бари з
  однаковим OHLC у першій спробі синтетичних даних самі ненавмисно
  утворили валідні рівні (≥3 однакових дотики), які забили tie-break
  замість очікуваного сигналу — довелося вставляти рівні напряму в
  `store` для детермінованого тесту. Залишено як задокументовану
  властивість поведінки (не "виправлено"), бо zero-proximity-gate —
  буквальне читання формул ТЗ, а не очевидна помилка; звужувати його
  довільним порогом було б ще одним недокументованим [Інженерним
  рішенням] без опори на текст ТЗ.
- Тести (`tests/`, разом 137 тестів, усі проходять): додав
  `test_backtest_engine.py` — юніт-тести чистих хелперів
  (`_day_open`, `_warmup_index`, `_simulate_trade_outcome` з усіма
  гілками виходу: TP/SL/same-bar-SL-priority/time_stop/дані
  закінчились) і 5 наскрізних інтеграційних сценаріїв через
  `run_backtest()`: повний ланцюжок Модулі 2→10 до TP-виходу, до
  SL-виходу, відхилення через відсутність TP-рівня (Модуль 5),
  відсутність активних рівнів, порожня M15-історія.

Запуск тестів:
```bash
pip install -r requirements.txt
pytest -q
```

Інженерні рішення в цих трьох модулях, явно позначені й калібровані
через конфіг (не хардкод): `risk.sl_tech_offset_points=1.5` (середина
діапазону 1-2 пункти, 11.7.2), `risk.gas_tank_local_extreme_lookback_bars=20`
("новий локальний екстремум", 11.6, формули в ТЗ немає),
`trade_lifecycle.max_bars_open=20` (~5 год на M15, ТЗ лише називає
параметр, не значення). "Протилежний рівень" (11.5) витлумачено як
рівень **іншого типу** відносно вхідного сигналу — задокументовано
в docstring entry_planner.py з обґрунтуванням.

Інженерні рішення, зафіксовані в коді level_engine.py і явно позначені
як такі, що підлягають каліброванню на бектесті (п. 13.2):
`AVG_BAR_SIZE_WINDOW=20`, `HISTORICAL_REPEAT_SPAN_DAYS=180`,
`MIRROR_TOLERANCE_EPS_MULT=2.0` — у ТЗ ці константи не задані явно.

## ✅ Етап 1 — наскрізне логування (§6) — готово

Кожен модуль пише **рівно один запис на виклик** у `logs/pipeline_{date}.jsonl`
через `PipelineLogger` (п. 6.1), незалежно від результату. Логування — opt-in:
без `logger` усі функції поводяться як раніше.

| Модуль | Функція з логом | Ключові `checks` |
|---|---|---|
| 2 | `level_engine.update_on_new_h1_bar(..., logger)` | `touched_levels_count`, `min_touch_distance` (один запис на H1-бар) |
| 3 | `classify_with_tie_break`, `log_pattern_winner`, `log_no_pattern` | `competing_candidates`, `approach_bias` |
| 4 | `confirm_and_log` | `adr`, `impulse_strength` |
| 5 | `entry_planner.plan_entry_and_log` | `tp_level_found`, `rr_at_first_candidate`, `tp_iteration_count` |
| 6 | `stop_engine.log_stop_evaluation` | `sl_calc`, `sl_tech`, `sl_tech_within_1_2x_calc`, `rr`, `rr_min_check`, `atr_daily_min_ratio`, `gas_tank_ok` |
| 7 | `trade_lifecycle.compute_deadline_and_log` | `deadline_bar_time`, `bars_remaining` |
| 8 | `probability.compute_probability_and_log` | 4 компоненти, `ml_probability`, `tau` |
| 9 | `trade_manager.check_daily_limit_and_log` | `daily_risk_used_pct`, `daily_risk_limit_pct`, `trades_count`, `consecutive_losses`, `max_consecutive_losses` |
| 9.5 | `portfolio_risk.check_portfolio_limit_and_log` | `correlation_group`, `group_risk_pct`, `max_group_risk_pct` |
| 12 | `session_filter.is_session_blocked_and_log` | `session_block_window` (`skipped` при блокуванні) |
| 10 | `decision_engine.evaluate_signal_and_log` | усі 6 гейтів `_CHECK_ORDER` |
| 10 | `broker.submit_order(..., logger)` / `reconcile_pending_acks(..., logger)` | подія `submit_order`; подія `order_ack` (`executed` / `presumed_rejected_by_ea`) |

**Немає мовчазних дір.** У `backtest/engine.py::_process_signal` (єдиний
оркестратор до етапу 2) сигнал, відхилений на кроці N, лишає `skipped` з
`reason: upstream_rejected: ...` у всіх модулях, до яких не дійшов, — ланцюжок
за ключем `bar_time + symbol` завжди повний (п. 6.2). Один сигнал → рівно
11 записів по модулях 2, 3, 4, 5, 6, 7, 8, 9, 9.5, 10 (decision_engine), 12
(`tests/test_pipeline_logging.py::test_dod_one_signal_...`). Записи `broker`
— окремі події після рішення (submit / ack), тому в цей підрахунок не входять.

**Що НЕ логується навмисно:** стан `pending` у `reconcile_pending_acks` (нічого не
змінилось; цикл кожні кілька секунд засмічував би журнал) і "порожні" M15-бари
в бектесті (`run_backtest(..., log_idle_bars=False)` за замовчуванням —
сотні тисяч рядків на історії). Live-runner (етап 2) має викликати
`log_no_pattern()` на кожен M15-бар без кандидата.

**Звіти:**
- `python -m utils.summary_report --summary 2026-09-17` → `logs/summary_2026-09-17.md`
  (§6.3: по модулях — записів/passed/rejected/skipped, топ-3 причини відмов, прийняті накази).
- `python -m utils.slippage_report --date 2026-09-17` → `logs/slippage_2026-09-17.md` (§6.4).
- Обидва працюють на порожньому дні (0 угод) без падіння.

**Відкрите питання (слідж).** Контракт EA не передає ціну виконання
(`_status.json`: лише `ticket`/`opened_at`). Тому: якщо в `_status.json` з'явиться
`open_price`, `reconcile_pending_acks` запише його як `fill_price`, і звіт порахує
слідж у пунктах; доти слідж = `n/a`, а частота впирання в поріг дрейфу оцінюється
**проксі** (|close M15-бару сигналу − entry_price| проти
`execution.max_entry_drift_points`, дзеркало `InpMaxEntryDriftPoints`). Рекомендація
для `.mq5`: додати `open_price` і `last_reject_reason` у `_status.json`.

Тести: 161 (137 попередніх + 24 нових у `tests/test_pipeline_logging.py`).

## ✅ Етап 2 — `main.py` + `execution/runner.py` (§7, §19.3, §19.5) — код готовий, тести написані, НЕ запускались

```bash
python main.py --dry-run                 # без запису _order.csv (would_have_accepted у журнал)
python main.py --symbol EURUSD           # один символ
python main.py --rebuild-levels          # ручний повний рескан Модуля 2, далі звичайна робота
MT5_FILES_DIR=/path/to/Files python main.py --dry-run     # або --files-dir
```
Пріоритет директорії: `--files-dir` > `MT5_FILES_DIR` > `paths.mt5_files_dir`.

**Старт (§5):** `AppConfig.load()` -> `StateStore.instance()` + `config_version` у SQLite ->
`recover_state()` -> рівні (з SQLite, або offline-побудова, якщо їх ще нема) -> лише потім потоки.
**Потоки:** по одному `SymbolWorker` на символ (FileWatcher H1+M15) + один `ReconcileWorker`
(`reconcile_pending_acks` кожні `execution.reconcile_interval_sec`, за замовчуванням 5 с, і
відстеження закриття позицій по `_status.json`).
**Shutdown:** SIGINT/SIGTERM лише виставляють `stop_event` — поточний бар дообробляється
(включно з `write_order_csv -> ack -> лічильник`), далі `wal_checkpoint(TRUNCATE)` і `store.close()`.

**Live vs бектест (задокументовані [Інженерні рішення]):**
- Підтвердження (Модуль 4) потребує `confirmation_window_bars` барів ПІСЛЯ сигналу, тому переможець
  tie-break чекає в черзі `_awaiting` (лише в пам'яті — при рестарті ці кандидати губляться, наказ
  не з'являється). Фінальні записи Модулів 4→10 пишуться під `bar_time` сигналу (§6.2).
- Дотиковий бар перевіряється на j=i і j=i+1; `false_breakout_nbar` (n≤5) ловиться перевіркою
  старіших барів, що вже за рівнем (гілка без побічних ефектів у `rebound_progress`).
- Одна позиція на символ (як у бектесті): `PositionBook` + pending `order_acks`.
- `--dry-run`: `_order.csv` не пишеться, лічильники ризику не змінюються; позицію імітує
  `PositionBook` із дедлайном Модуля 7.
- Критична секція "перевірити ліміт → записати наказ → лічильник" — `StateStore.critical_section()`
  (той самий RLock, що й `transaction()`).
- Виняток в обробці бару не валить процес: ERROR у лог + запис `module=1 / runner` у журнал +
  лічильник повторних невдач (`watcher.invalid_row_fail_after`).
- Watcher-засів: на старті вотчер отримує останні бари з CSV, тож стартовий бар не обробляється як
  новий; бари, що прийшли, поки процес був вимкнений, пропускаються (рівні лікує `--rebuild-levels`).

**Відкриті питання:**
- Результат угоди (win/loss) для `consecutive_losses` береться з ОПЦІЙНИХ полів `_status.json`
  (`last_trade_result` або `last_close_profit`). Поточний контракт EA їх не має — без розширення
  `.mq5` закриття позиції лише знімає її з реєстру, результат не записується (WARNING).
- У `_order.csv` іде `bar_time` бару СИГНАЛУ (як у бектесті), а наказ пишеться після вікна
  підтвердження (≥ `confirmation_window_bars` M15-барів пізніше). Якщо `InpMaxDecisionAgeMin`
  в EA менший за це вікно, EA відхилятиме наказ як застарілий — звірити значення в терміналі.
- Ризик наказу, який EA відхилив (`presumed_rejected_by_ea`), з `daily_risk_counters` не повертається
  (у `StateStore` немає операції зменшення) — консервативно.

Нові методи `StateStore`: `critical_section()`, `archive_all_levels()`, `get_order_ack()`,
`get_latest_executed_ack()`; `close()` тепер дописує WAL.
Тести: `tests/test_runner.py` (послідовність викликів Модулів 3→10, dry-run, аварійний стоп,
виняток у пайплайні, рестарт зі SQLite, осиротілий `_order.csv`, звірка закриття позиції).

## ✅ Етап 3 — дашборд `dashboard/` (§8) — запускався через AppTest на порожніх і наповнених даних (`tests/test_dashboard.py`), на живому рушії не бачений

```bash
python main.py --dashboard            # рушій + дашборд ОДНІЄЮ командою (http://127.0.0.1:8501)
streamlit run dashboard/app.py        # лише дашборд (перегляд без запущеного рушія)
```
`--dashboard-port` / `--dashboard-host` (за замовч. `127.0.0.1` — на «Керуванні» є стоп-кнопка й live-перемикач без
автентифікації). Дашборд — окремий процес (`dashboard/launcher.py`): падіння UI не валить рушій; при shutdown
`main.py` зупиняє його SIGTERM→kill. `--files-dir` і `--config` main.py передаються дашборду через `MT5_FILES_DIR` /
`GERCHIK_CONFIG`.
Шляхи (MT5 Files / logs / SQLite) — у сайдбарі; дефолти `MT5_FILES_DIR` > `paths.*` з `settings.yaml`
(відносні шляхи рахуються від кореня проєкту). Якщо `main.py` запущено з `--files-dir` — вкажи ту саму директорію.

| Файл | Що робить |
|---|---|
| `dashboard/data_access.py` | Лише читання: хвіст CSV (без читання всього файла), `_status.json`, `pipeline_*.jsonl`, SQLite через `mode=ro`. Немає файла/таблиці → порожній результат, не виняток. Побудова ланцюжка `bar_time+symbol` (§6.2), витяг сигналів Модуля 10, останній 9.5 по групах, м'яка залежність від `decision.live_gate` (Етап 5). |
| `dashboard/app.py` | 5 сторінок: **Огляд** (ціна, рівні з σ(L), позиція, mtime CSV), **Графік** (свічки H1/M15 на altair, що йде разом зі streamlit — нової залежності немає; рівні, сигнали, Entry/SL/TP обраного сигналу), **Журнал рішень** (фільтри symbol/module/result/reason, клік по рядку → ланцюжок 1→12 з явними «дірами»), **Ризик/PnL** (денний ризик, угод, збитків поспіль, `group_risk`, крива з `order_acks`, RR прийнятих), **Керування**. |

**Керування — як дашборд впливає на runner (flag-based, без нових cross-file імпортів):**
дашборд пише в 3 нові таблиці `state/store.py` (`symbol_enabled`, `symbol_mode`, `runtime_flags`),
`RuntimeControl(store=store)` (`main.py`) читає їх на кожному M15-барі разом із in-memory прапорцями.
- **Стоп-кнопка** = `runtime_flags.emergency_stop='1'`: нові сигнали не розглядаються (запис `skipped: symbol_disabled_or_emergency_stop`); відкриті позиції не закриваються. Зняття — з підтвердженням.
- **Увімкнення/вимкнення символу** = `symbol_enabled` (немає рядка = увімкнено).
- **Режим dry-run/live** = `symbol_mode`. `SymbolRunner._effective_dry_run()`: `--dry-run` процесу АБО `symbol_mode='dry_run'`. Дашборд може лише примусово знизити режим до dry-run або зняти власне обмеження; live-запис `_order.csv` без `--dry-run` лишається дефолтом `main.py`. Кнопка «Дозволити live» активна лише коли всі критерії gate виконані, і перевіряється ще раз під час запису.
- **Gate (Етап 5) — тепер написаний** (див. розділ «Етап 5» нижче). `load_gate_view()` лишається fail-safe: якщо `decision/live_gate.py` відсутній/впав, live заблоковано з поясненням.
- Параметри `settings.yaml` — read-only з `config_version`, `sha256` та історією `config_versions`.

**Відомі обмеження (задокументовано, не «виправлено»):**
- ~~Реалізований PnL ніде не зберігається~~ — **виправлено (fix-крок 3)**: `order_acks.pnl_r` (див. «Журнал виправлень»); еквіті-крива — кумулятивний R. Поки EA не віддає результат у `_status.json`, крива лишається кількістю угод.
- Ліміт денного ризику і `group_risk` беруться з останніх записів Модулів 9/9.5 у журналі, а не перераховуються; без записів — «н/д».
- `PositionBook` живе в пам'яті `main.py`, тому позиція на «Огляді» — з `_status.json`, а не з реєстру процесу.

## ✅ Етап 4 — `backtest/calibrate.py` (§13.2) — код і тести готові, на реальній історії НЕ запускався

```bash
python -m backtest.calibrate --symbol EURUSD      # walk-forward; друкує старі | підібрані | прийняті ваги, пише нову config_version
python -m backtest.calibrate                      # усі символи конфіга (пул угод)
python -m backtest.calibrate --no-write           # лише звіт, settings.yaml і SQLite не змінюються
python -m backtest.calibrate --check-staleness    # бектест поточних ваг на останньому вікні -> прапорець recalibration_needed
python -m backtest.calibrate --check-due          # чи настав каденс (cadence_days / cadence_trades)
```
Параметри — секція `calibration:` у `settings.yaml` (вікна, каденс, поріг застарілості, сітки, ліміти).

**Ключове [Інженерне рішення] — мета оптимізації.** `ml_probability`/`tau` ніде не є гейтом (`decision_engine`
їх не читає, EA лише отримує в `_order.csv`), тож PnL бектесту від `scoring.weights` не залежить. Тому:
- `levels.strength_weights` (впливають на набір угод: tie-break, пруннінг) — покоординатний пошук,
  метрика `calibration.objective` (expectancy | total_r | sharpe), бектест на кожного кандидата
  (`touches` = 1.0 фіксована як якір масштабу σ(L); не більше `max_strength_evals` бектестів на вікно);
- `scoring.weights` — повний перебір симплекса (крок 0.1, сума 1.0), метрика — expectancy ТОП-частки угод за p̂
  (`scoring_keep_fraction`): «якби p̂ був фільтром». Дешево — компоненти p̂ зберігаються в `ClosedTrade`
  (нові поля `level_strength`, `impulse_strength`, `approach_bias` з дефолтами — старий код не ламається).

**Схема:** ковзні (train → наступний test поза вибіркою) → на кожному фолді підгонка + порівняння старих/нових ваг
поза вибіркою → нові ваги ПРИЙМАЮТЬСЯ лише якщо об'єднана метрика поза вибіркою покращилась
(`require_oos_improvement`; окремо для strength і scoring; замало угод/фолдів → ваги не змінюються) →
фінальна підгонка на найсвіжішому вікні. Кожен запуск створює НОВУ `config_version` (`YYYY-MM-DD_vN`),
навіть коли ваги лишились старими; старий `settings.yaml` архівується в `config/versions/`, новий пишеться
атомарно точковою заміною трьох рядків (коментарі зберігаються), звіт — `logs/calibration_<version>.md`.

**Застарілість:** `evaluate_staleness()` — ковзний expectancy за останні `staleness_window_trades` угод <
`staleness_expectancy_min` → `runtime_flags.recalibration_needed='1'`; дашборд показує банер на «Ризик/PnL» і «Керування».
Менше N угод — прапорець не піднімається.

**Відомі обмеження (не «виправлено»):**
- Ваги в конфізі ГЛОБАЛЬНІ: калібрування на одному символі застосовується до всіх (звіт про це попереджає).
- ~~`--check-staleness` рахує лише по симульованих угодах~~ — **виправлено (fix-крок 3)**: якщо реалізованих R живих угод
  ≥ `staleness_window_trades`, використовуються вони (`[реалізовані R]` у виводі), інакше — симуляція, як раніше.
- **Швидкодія не перевірена на реальних даних.** Смоук на 200 днях синтетики (0 угод) зайняв ~4.5 хв; бектест
  дорогий (`classify_pattern` на кожен рівень на кожному барі, див. Модуль 11). Регулюється `max_strength_evals`,
  `train_days`, `strength_grid`. Однакові бектести кешуються в межах запуску.
- ~~3 тести `test_loader.py` падали без `fixtures/EURUSD_H1_sample.csv`~~ — файл є в проєкті, тести зелені.

Тести: 204 проходять (+38 у `tests/test_calibrate.py`: метрики, вікна без lookahead, сітки, пошук, застарілість,
каданс, запис версії, walk-forward на підміненому бектесті з прийняттям/відхиленням, CLI, смоук на справжньому рушії).

## ✅ Етап 5 — Dry-run → Live gate (§16) — код і тести готові, на живому dry-run НЕ запускався

`gate.*` у `settings.yaml` (`min_dryrun_days: 30`, `min_dryrun_trades: 20`, `max_dryrun_drawdown_pct: 0.10`;
секція опційна, дефолти = ТЗ; значення валідуються в `AppConfig`). Нова `config_version` (`2026-09-29_v1`) — §15.

`decision/live_gate.py::check_gate_criteria(symbol, config, store, now=None) -> GateStatus`
(`.criteria` — три `Criterion(passed, detail, actual, required)`, `.all_passed`, `.blockers`):

| Критерій | Як рахується |
|---|---|
| `min_dryrun_days` | ПОВНІ доби від `symbol_dryrun_state.started_at` (час першого запуску dry-run по символу; `INSERT OR IGNORE` — не скидається) |
| `min_dryrun_trades` | угоди, що пройшли ВЕСЬ пайплайн у dry-run (`DecisionEngine.accepted`, запис у `dryrun_trades` на `_commit`), відкриті + закриті |
| `max_dryrun_drawdown_pct` | макс. просадка складної еквіті-кривої `equity *= 1 + pnl_r * risk_pct` по ЗАКРИТИХ угодах; без закритих угод — **False** (fail-closed) |

**Симуляція PnL:** `SymbolRunner._track_dryrun()` на кожному M15-барі викликає `settle_dryrun_trades()` — той самий
`simulate_trade_outcome` (публічний аліас у `backtest/engine.py`), що й у бектесті (SL/TP/time_stop, песимістично
при одночасному зачепленні), але на живому потоці. Симуляція стартує з бару ПІСЛЯ бару рішення (`decided_bar_time`),
не після бару сигналу — інакше було б lookahead у вікно підтвердження. Закрита угода знімається з `PositionBook`
(як у live це робить `ReconcileWorker`).

**Дашборд:** «Керування» показує кожен критерій окремо з причиною; «▶ Дозволити live» активна лише коли всі три
зелені, і gate перевіряється повторно на стороні запису (`_cb_mode`). Вмикає live все одно оператор.

**Відомі обмеження (не «виправлено»):**
- ~~`python main.py` без `--dry-run` стартував у LIVE без перевірки gate~~ — **виправлено (fix-крок 1)**: `_effective_dry_run()`
  тепер fail-closed. Live-запис `_order.csv` лише коли `symbol_mode='live'` (дашборд, після gate) або процес запущено з
  `--force-live` (свідомий обхід gate, WARNING у лозі). Немає рядка `symbol_mode` або SQLite недоступна → dry-run.
  `--force-live` не перебиває примусовий `dry_run` з дашборда. **Зміна поведінки:** голий `python main.py` більше не пише ордери.
- ~~Dry-run не застосовував `trades_per_day` / `max_consecutive_losses`~~ — **виправлено (fix-крок 2)**: у dry-run ті самі
  ліміти рахуються з `dryrun_trades` (live-лічильники не чіпаються).
- Вхід у симуляції — по `entry_price` одразу, без спреду/проковзування (як у бектесті); реальний slippage — лише `slippage_*.md`.
- Черга `_awaiting` (кандидати, що чекають підтвердження) живе в пам'яті: рестарт губить їх, але вже записані
  dry-run угоди й `started_at` живуть у SQLite і симуляція продовжується.

Тести: 241 проходять (+31 у `tests/test_live_gate.py`, +3 інтеграційні в `tests/test_runner.py`; два тести
`test_calibrate.py` більше не зашиті на конкретну версію конфіга).

## 🛠 Журнал виправлень (fix-кроки, по відомих обмеженнях)

**Крок 1 — live fail-closed (§16).** `SymbolRunner._effective_dry_run()`: live-запис `_order.csv` лише за
`symbol_mode='live'` (дашборд після gate) або `--force-live`; немає рядка / помилка SQLite → dry-run. ⚠ Голий
`python main.py` більше не пише ордери.

**Крок 2 — ліміти ризику.**
- *Знайдено нову помилку (її не було в списку):* правило 11.8 «3 збитки поспіль → стоп ДО НАСТУПНОГО ДНЯ» не скидалось —
  лічильник знімав лише виграш, а нових угод після стопу немає, тож символ у live блокувався назавжди.
  Тепер `consecutive_losses.last_loss_day` (день за `_status.json.updated_at`, у часі брокера): стоп діє лише в цей
  день, наступного дня серія починається з нуля. Старі БД мігруються автоматично (`ALTER TABLE`), старий рядок без дня
  лишається заблокованим (консервативно).
- Dry-run тепер застосовує `trades_per_day`, `daily_risk` і стоп після збитків із `dryrun_trades`, не чіпаючи
  live-лічильники (`check_daily_limit(..., dry_run=True)`).

**Крок 3 — реалізований PnL.** `order_acks` + `rr`, `result`, `pnl_r`, `pnl_source`, `closed_at`. Записується при
закритті позиції (`ReconcileWorker`): `last_close_r` з `_status.json`, якщо EA його дає (`pnl_source='ea_r'`), інакше
**оцінка** win=+rr, loss=−1 (`'estimated_from_rr'`; не бачить time-stop і ручні закриття). Дашборд: крива = кумулятивний R.
`--check-staleness` бере реалізовані R, коли їх ≥ вікна. ⚠ Поточний EA `last_trade_result` / `last_close_r` у
`_status.json` НЕ пише — без розширення `.mq5` результати в live не фіксуватимуться (WARNING у лозі).

**Крок 4 — швидкодія `classify_pattern`: гейт близькості.** Формули 11.3.x буквально спрацьовували й для рівнів за сотні
пунктів від ціни (ще й ганяли БСУ→БПУ-прогрес далеких рівнів). Тепер бар «атакує» рівень, лише якщо дистанція його
діапазону до рівня ≤ `signals.proximity_avg_bar_mult` × сер. розмір бару (за замовч. 2.0; `0` = буквальна поведінка ТЗ).
Замір (20 000 M15, 40 рівнів, синтетика): 34.8 с → 4.8 с, кандидатів 594 857 → 51 214. Це [Інженерне рішення, калібрується]
— поріг 2.0 узято навмання, перевірити на реальній історії (Етап 6).

**Крок 5 — структура (Етап 7.2), свідомі рішення:**
- `execution/decision_engine.py` → **`decision/decision_engine.py`** (за деревом §9). Імпорти оновлено.
- `execution/position_tracker.py` — **винесено** з `broker.py` (звірка §4.1, `read_status_json`); `broker` реекспортує
  імена, старі імпорти працюють.
- `config/news_calendar.csv` — **видалено зі структури як застарілий залишок** (файла немає, жоден модуль не спирається,
  формату й логіки фільтра новин ТЗ не задає). Якщо потрібен новинний фільтр — окремий пункт ТЗ.

## ⏭️ Наступні кроки

Див. `ТЗ_Gerchik_Signal_Engine_Продовження_Етапи.md`. Етапи 1–5 готові (2, 3, 5 без прогону на живих даних, 4 без
прогону на реальній історії); 7.2 виконано; залишились 6 (калібрування на реальній історії) і 7.1 (E2E-тест одного бару).
