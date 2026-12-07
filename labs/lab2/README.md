# ЛР № 2. Перевозки с выбором вида транспорта (вариант 17)

Сетевая ЛП-модель потока минимальной стоимости: 4 склада → 5 магазинов,
2 вида транспорта (авто / ж/д) со своими тарифами и пропускными способностями.

## Запуск

```bash
pip install -r ../requirements.txt
python main.py
```

## Результаты (папка results/)

| Файл | Содержимое |
|---|---|
| `flows_base.csv` | потоки по дугам (базовый сценарий) |
| `flows_arc_failure.csv`, `flows_demand_up.csv` | потоки сценариев |
| `bottlenecks.csv` | насыщенные дуги и теневые цены ёмкости |
| `scenarios.csv` | сводка сценариев |
| `network_base.png`, `network_arc_failure.png` | схема сети с потоками |
| `network_base.mmd`, `network_arc_failure.mmd` | то же в формате Mermaid (для ноутбука) |
| `solver_log.txt` | лог: статусы, проверка балансов, жадная эвристика |

Данные варианта: `data/variant_data.json` (seed = 10010, N = 10, Q = 0, Y = 26, V = 17).
