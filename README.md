# Ранжирование объявлений в поиске (Avito Bootcamp)

Задача - присвоить каждому показу объявления в поисковой выдаче числовой `score` так, чтобы объявления с открытием карточки (`target = 1`) и контактом (`target = 3`) оказались выше. Целевая метрика - **NDCG@10** по выдачам с хотя бы одним действием, с лексикографическим tie-breaking по `item_id`.

- **Итоговое решение:** [v3_transductive/search_ranking_v3_transductive.ipynb](v3_transductive/search_ranking_v3_transductive.ipynb)
- **Итоговый сабмит:** [v3_transductive/submission-top10.txt](v3_transductive/submission-top10.txt)
- **Лучший результат на Stepik (10 466 выдач):** **`NDCG@10 = 0.32461806`** (пример из задания - `0.28773131`)

---

## Итоговый вариант и почему именно он

Победителем на реальном тесте стал **`v3_transductive` (`0.32461806`)** - ансамбль из 5 моделей на 144 признаках:
- **CatBoost `QuerySoftMax`** (`depth=6`, вес `0.24`) и (`depth=7`, вес `0.20`)
- **XGBoost `count:poisson`** на активных выдачах с таргетом `target / ideal_dcg` (вес `0.20`)
- **LightGBM `Binary Decomposition`** (`P(target > 0) + 2 · P(target == 3)`, без сырого `location_id`, вес `0.20`)
- **LightGBM `rank_xendcg`** (3 сида, без сырого `location_id`, вес `0.16`)
- Объединение скоров внутри `search_id`: **`0.5 · group_zscore + 0.5 · group_rank_gauss`**.

**Почему он обошёл остальные версии:**
1. **Против строго каузальных версий (`v2`, `v3_causal` - `0.30046` на Stepik):** `v3_transductive` использует траекторию `pctr` повторяющихся `item_id` внутри сплита (сортировка по `item_age_days` с точностью до секунд). Так как онлайн-модель `pctr` обновляется после клика, рост `pctr` на следующем показе того же объявления даёт сильный сигнал (**+0.02415 NDCG@10** на реальном тесте).
2. **Против `v3_transductive_hedge` (`0.32209`):** разбавление трансдуктивного ансамбля каузальной моделью (35%) ослабило ранжирование на повторяющихся объявлениях.
3. **Против `v4_transductive` и `v4_v3_superblend` (`0.32434`):** добавление 34 производных признаков (`vel_next = Δlogit / (Δhours + 0.05)`, 2-step и др.) внесло шум на показах с разницей в несколько секунд, а переход на чистый `group_zscore` ухудшил устойчивость к выбросам.
4. **Против `v5_final_transductive` (`0.32361`):** двойное ранговое сжатие (`rank_gauss` внутри 3 сидов + `0.75 · rank_gauss` при блендинге) сгладило уверенные отрывы `pctr`-скачков, тогда как баланс `0.5 · zscore + 0.5 · rank_gauss` в `v3_transductive` сохранил и масштаб отрыва, и защиту от выбросов.

Если требуется **строго онлайн-совместимое решение** без взгляда в будущие показы внутри теста, лучшей версией является [v3_causal/search_ranking_v3_causal.ipynb](v3_causal/search_ranking_v3_causal.ipynb) (`Day 4 = 0.30503`, `Day 3 = 0.29821`, Stepik `0.30046`).

---

## Схема валидации

- **Временное разбиение с embargo 1 день** (исключает утечку 24-часового окна таргета):
  - Основной фолд **Day 4**: обучение `days 0–2`, пропуск `day 3`, валидация `day 4` (6 397 активных выдач).
  - Контрольный фолд **Day 3**: обучение `days 0–1`, пропуск `day 2`, валидация `day 3` (5 938 активных выдач).
- **Прокси реальной плотности теста:** в `train` ~19k выдач/день, а в `test` ~5.9k выдач/день (в 3.2 раза реже). Для честной оценки трансдуктивных признаков Day 4 проверялся на подвыборке 5.9k выдач и на 3 непересекающихся чанках по ~6.3k выдач. Локальная оценка `v3_transductive` при плотности теста (`0.32381`) совпала со Stepik (`0.32462`) с точностью `0.0008`.

---

## Попробованные подходы и результаты

### 1. Эволюция признаков

| Набор | Кол-во | Что добавлено | Day 4 (LGBM) | Day 3 (LGBM) | Итог |
| --- | ---: | --- | ---: | ---: | --- |
| `v0` | 1 | Только `pctr` | 0.26356 | 0.25840 | Бейзлайн |
| `v1` | 31 | Базовые признаки из `search_ranking.ipynb` (Poisson) | 0.28022 | 0.27603 | Старт |
| `v2` | 66 | Групповые `pctr` (`pctr_share`, `pctr_rank_desc`, `pctr_vs_top2`, `zscore`, `logit`), price/age z-score, внутригрупповые ранги user-истории (`abs_price_vs_user_median_rank`, `user_item_views_7d_rank`) | 0.28300 | 0.28115 | +0.00278 |
| `v3` | 90 | Расширенные тексты (`word_jaccard`, `prefix3/4`, `first_match_pos_ratio`, `[скрыто]`) + char n-gram (3–5) TF-IDF cosine и их ранги | 0.28886 | 0.28645 | +0.00864 к `v1` |
| `v4` | 98 | `v3` + OOF target encoding (`category`, `location_id`) | 0.28877 | 0.28689 | Без прироста, отброшено |
| `v5` | 102 | `v3` + word TF-IDF cosine, `SVD(32)` (запрос–заголовок и заголовок–центроид выдачи), отрывы `pctr_gap_above/below`, `search_pctr_entropy`, агрегаты `(search_id, location_id)` *(на LGBM `rank_xendcg noloc`)* | 0.30230 | 0.29627 | +0.00188 к `v3` на XENDCG |
| `v6a` | 118 | `v5` + границы `pctr_vs_top3/5/10`, deal/freshness взаимодействия, word bigram TF-IDF `(1, 2)` | 0.30227 | 0.29672 | Вошло в трансдуктивную ветку |
| `v6_transductive` | 144 | `v6a` + хронологическая траектория `pctr` по `item_id` (внутри дня и внутри 5-дневного сплита: `next`, `prev`, `same_query`, `fut_mean`, `past_mean`, `age_to_next`, ранги внутри выдачи) | **0.35049** *(test-dens 0.3241)* | **0.33035** | **Главный прирост (+0.024 на Stepik)** |
| `v4_traj` | 178 | `v6_transductive` + `Δlogit`, скорость `Δlogit / Δhours`, 2-step, `fut_max`/`past_min` | 0.35193 *(test-dens 0.3203)* | - | Шумнее на реальном тесте |

Дополнительно проверялись и были отброшены:
- **Прошлая история `item_id` с лагом ≥ 2 дней** - снизила 3-chunk прокси (`0.31985 → 0.31826`).
- **Каузальная (только прошлые показы) траектория `pctr`** - почти нейтральна при плотности теста (`0.30056 → 0.30058`).
- **RuBERT-tiny2 (HuggingFace)** - не вошла из-за обрывов скачивания весов со стороны HF CDN.

### 2. Переобучение LightGBM на `location_id`

Анализ `feature_importance (gain)` показал, что LightGBM переобучается на высококардинальном категориальном `location_id` (1 332 значения) из-за жадного Fisher-разбиения:
- Исключение сырого `location_id` из LightGBM (при сохранении `location_share`, `n_unique_locations`, `location_diversity`) подняло `LGBM Poisson` с `0.29055` до **`0.30121`** (**+0.01066**), а `LGBM XENDCG` - с `0.29499` до **`0.30113`** (Day 4) и **`0.29848`** (Day 3).
- В CatBoost (ordered target statistics) и XGBoost сырой `location_id`, наоборот, улучшал качество.

### 3. Сравнение моделей, лоссов и архитектур (каузальный режим, `v3`/`v5`)

- **Listwise и pairwise лоссы** (`CatBoost QuerySoftMax`, `CatBoost PairLogitPairwise`, `LightGBM rank_xendcg`) уверенно обошли классический `LambdaRank` (`0.3034` / `0.3017` / `0.3023` против `0.2784`).
- **Декомпозиция таргета** `P(target > 0) + 2 · P(target == 3)` (бинарный logloss) оказалась одной из лучших моделей для ансамбля, а в трансдуктивном режиме `LightGBM Binary Decomp (noloc)` стала лучшей одиночной моделью при плотности теста (`0.32415`).
- **PyTorch `Set-Transformer`** (2 слоя self-attention по всем объявлениям выдачи одновременно, ListNet loss) набрал `0.29909` (Day 4) / `0.29308` (Day 3) соло и улучшил 6-модельный GBDT-ансамбль на обоих фолдах (`0.30522 → 0.30525` Day 4, `0.29702 → 0.29766` Day 3).
- **Two-Stage Top-20 Reranker** (CatBoost поверх top-20 кандидатов) переобучался на OOF-скоре первого этапа (`0.29816` соло, `+0.00006` в бленде) и не был включён в финал.

---

## Сводная таблица версий и попыток на Stepik

| Версия | Описание | Day 4 (test-dens / 3-chunk) | Day 4 (full) | **Stepik LB (10 466 выдач)** | Сабмит |
| --- | --- | ---: | ---: | ---: | --- |
| **`v3_transductive`** *(итоговый)* | 5 GBDT, 144 фичи, `0.5z + 0.5rg` | 0.323809 *(1-chunk)* | **0.354065** | **`0.32461806`** | [submission-top10.txt](v3_transductive/submission-top10.txt) |
| `v4_v3_superblend` | 60% `v4_transductive` + 40% `v3_transductive` | - | - | `0.32434405` | [submission-top10.txt](v4_v3_superblend/submission-top10.txt) |
| `v5_final_transductive` | 18 моделей (6 × 3 сида), 144 фичи, `0.25z + 0.75rg` | **0.323101** *(3-chunk)* | 0.351770 | `0.32360601` | [submission-top10.txt](v5_final_transductive/submission-top10.txt) |
| `v3_transductive_hedge` | 65% `v3_transductive` + 35% `v2_best_v5_ensemble` | - | - | `0.32209210` | [submission-top10.txt](v3_transductive_hedge/submission-top10.txt) |
| `v3_causal` *(лучший каузальный)* | 9 каузальных моделей (`+PairLogit`, `+Tweedie`, `Set-Transformer`) | 0.305034 | 0.305034 | `0.30046478` | [submission-top10.txt](v3_causal/submission-top10.txt) |
| `v4_transductive` | 5 GBDT (`+PairLogit`), 178 фич, `group_zscore` | 0.323031 *(3-chunk)* | 0.353365 | - | [submission-top10.txt](v4_transductive/submission-top10.txt) |
| `v3_transductive_lgb_bin` | Одиночная `LGBM Binary Decomp (noloc)` на 144 фичах | **0.324147** *(1-chunk)* | 0.350490 | - | [submission-top10.txt](v3_transductive_lgb_bin/submission-top10.txt) |
| `v2_best_v5_ensemble` | 6 GBDT + 8% `Set-Transformer`, 102 фичи (`v5`) | 0.305278 | 0.305278 | - | [submission-top10.txt](v2_best_v5_ensemble/submission-top10.txt) |
| `v1_baseline` | Исходный ноутбук (`LGBM Poisson`, 31 фича) | 0.280980 | 0.280980 | - | - |

---

## Структура репозитория

```text
avito-bootcamp/
├── README.md                                  # Описание экспериментов и итогового решения
├── registry.py                                # Поиск DATA_DIR и автозапись версий в реестр
├── submissions_registry.csv                   # Машиночитаемый реестр всех версий и путей
├── DS Bootcamp Classic ML + LLM 27w1/         # Исходные данные и pack_submission.py
├── v1_baseline/
│   └── search_ranking.ipynb                   # Базовое решение
├── experiments/
│   └── search_ranking_experiments.ipynb       # Сводные таблицы абляций и сравнение моделей
├── v2_best_v5_ensemble/
│   └── search_ranking_best_v5_ensemble.ipynb  # Каузальный ансамбль v2 (7 моделей)
├── v3_causal/
│   └── search_ranking_v3_causal.ipynb         # Лучший строго каузальный ансамбль (9 моделей)
├── v3_transductive/                           # <-- ИТОГОВОЕ РЕШЕНИЕ (Stepik 0.32461806)
│   ├── search_ranking_v3_transductive.ipynb
│   ├── submission.csv
│   └── submission-top10.txt
├── v3_transductive_hedge/                     # Гибрид v3_transductive + v2
├── v3_transductive_lgb_bin/                   # Одиночная LGBM Binary Decomp на 144 фичах
├── v4_transductive/                           # Эксперимент с Δlogit, скоростью и PairLogit
├── v4_v3_superblend/                          # Бленд v4 + v3
└── v5_final_transductive/                     # 18-модельный 3-seed ансамбль
```

### Воспроизведение

1. **Данные:** тяжёлые файлы датасета исключены из Git (`.gitignore`). Скачайте их из задания и положите в папку `DS Bootcamp Classic ML + LLM 27w1/` рядом с `pack_submission.py`:
   - `DS Bootcamp Classic ML + LLM 27w1/train.csv.gz`
   - `DS Bootcamp Classic ML + LLM 27w1/test.csv.gz`
   - `DS Bootcamp Classic ML + LLM 27w1/sample_submission.csv`
2. **Зависимости:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost` (GPU). Для каузальных версий с `Set-Transformer` (`v2`, `v3_causal`) дополнительно нужен `torch`.
3. **Запуск:** откройте и выполните итоговый ноутбук [v3_transductive/search_ranking_v3_transductive.ipynb](v3_transductive/search_ranking_v3_transductive.ipynb). Путь к `DS Bootcamp Classic ML + LLM 27w1/` определяется автоматически относительно корня репозитория; готовые `submission.csv` и `submission-top10.txt` сохраняются в папку версии и регистрируются в [submissions_registry.csv](submissions_registry.csv).
