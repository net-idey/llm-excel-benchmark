import json
import time
from typing import Literal, Optional
import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

# 1. Строгая схема валидации выходных данных
class RequestRecord(BaseModel):
    category: Literal["hardware", "software_license", "maintenance", "cloud_infra"]
    item_name: str = Field(min_length=2)
    quantity: Optional[int] = Field(default=None, gt=0)
    budget: Optional[float] = Field(default=None, gt=0)
    currency: Optional[Literal["EUR", "USD", "RUB"]] = None
    is_urgent: bool

# 2. Тестовый набор (включая граничные случаи без бюджета и с несколькими позициями)
DATASET = [
    {
        "id": 1,
        "text": "Нужно срочно закупить 4 ноута ThinkPad T14 для новых аналитиков в Милан, бюджет примерно 4800 евро, дедлайн пятница",
        "gt": {"category": "hardware", "quantity": 4, "budget": 4800.0, "currency": "EUR", "is_urgent": True},
    },
    {
        "id": 2,
        "text": "Продление лицензий JetBrains All Products Pack на 12 человек, оплата по счету от юрлица, не горит, до конца месяца",
        "gt": {"category": "software_license", "quantity": 12, "budget": None, "currency": None, "is_urgent": False},
    },
    {
        "id": 3,
        "text": "Сломался МФУ на 3 этаже в переговорке, нужна диагностика или замена картриджа, контакт: Марко",
        "gt": {"category": "maintenance", "quantity": 1, "budget": None, "currency": None, "is_urgent": False},
    },
    {
        "id": 4,
        "text": "Заказ 2 мониторов Dell 27 4K + 2 док-станции, доставка в офис Венеции, ориентир 1100 EUR",
        "gt": {"category": "hardware", "quantity": 4, "budget": 1100.0, "currency": "EUR", "is_urgent": False},
    },
    {
        "id": 5,
        "text": "Уточнить стоимость подписки на облачный сервер GPU на 3 месяца для тестов ML-моделей",
        "gt": {"category": "cloud_infra", "quantity": 1, "budget": None, "currency": None, "is_urgent": False},
    },
    {
        "id": 6,
        "text": "Аварийная замена коммутатора в серверной, бюджет согласован до 950 долларов, сделать сегодня",
        "gt": {"category": "hardware", "quantity": 1, "budget": 950.0, "currency": "USD", "is_urgent": True},
    },
]

SYSTEM_PROMPT = """Ты — парсер корпоративных заявок. Извлеки данные из текста и верни ТОЛЬКО валидный JSON строго со следующими ключами:
- "category": строго одно из ["hardware", "software_license", "maintenance", "cloud_infra"]
- "item_name": краткое название объекта/услуги (строка)
- "quantity": общее количество единиц товара/лицензий (целое число > 0 или null, если не применимо)
- "budget": сумма бюджета (число или null, если бюджет не указан)
- "currency": одно из ["EUR", "USD", "RUB"] или null, если бюджет не указан
- "is_urgent": true, если есть слова срочно/аварийно/сегодня/дедлайн на этой неделе, иначе false.
Не выдумывай бюджет, если его нет в тексте."""

MODELS = ["qwen2.5:3b", "qwen2.5:7b", "llama3.1:8b"]
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

def evaluate_model(model_name: str):
    rows_out = []
    valid_json_count = 0
    total_fields = 0
    matched_fields = 0
    total_tokens = 0
    total_time = 0.0

    print(f"\n--- Тестирование модели: {model_name} ---")
    for row in DATASET:
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=model_name,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": row["text"]},
                ],
            )
            elapsed = time.perf_counter() - t0
            raw = resp.choices[0].message.content
            tokens = resp.usage.completion_tokens if resp.usage else 0
            total_tokens += tokens
            total_time += elapsed

            parsed = RequestRecord.model_validate_json(raw)
            valid_json_count += 1
            pred = parsed.model_dump()
            status = "OK"
        except (ValidationError, Exception) as e:
            elapsed = time.perf_counter() - t0
            total_time += elapsed
            pred = {}
            status = f"ERR: {type(e).__name__}"

        # Сравнение 5 контрольных полей с эталоном
        row_matches = 0
        for key, gt_val in row["gt"].items():
            total_fields += 1
            if pred.get(key) == gt_val:
                matched_fields += 1
                row_matches += 1

        rows_out.append({
            "model": model_name,
            "id": row["id"],
            "status": status,
            "field_score": f"{row_matches}/5",
            "latency_sec": round(elapsed, 2),
            "predicted_json": json.dumps(pred, ensure_ascii=False),
        })

    n = len(DATASET)
    summary = {
        "Model": model_name,
        "Schema Validity (%)": round(valid_json_count / n * 100, 1),
        "Field Accuracy (%)": round(matched_fields / total_fields * 100, 1),
        "Avg Latency (sec/row)": round(total_time / n, 2),
        "Throughput (tok/s)": round(total_tokens / total_time, 2) if total_time > 0 else 0,
    }
    return summary, rows_out

if __name__ == "__main__":
    # Сохраняем исходный Excel
    pd.DataFrame([{"id": r["id"], "request_text": r["text"]} for r in DATASET]).to_excel(
        "incoming_requests.xlsx", index=False
    )

    summaries = []
    all_details = []
    for m in MODELS:
        try:
            s, d = evaluate_model(m)
            summaries.append(s)
            all_details.extend(d)
        except Exception as err:
            print(f"Модель {m} пропущена ({err})")

    df_summary = pd.DataFrame(summaries)
    df_details = pd.DataFrame(all_details)

    print("\n=== ИТОГОВАЯ ТАБЛИЦА БЕНЧМАРКА ===")
    print(df_summary.to_string(index=False))

    with pd.ExcelWriter("benchmark_report.xlsx", engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Summary", index=False)
        df_details.to_excel(writer, sheet_name="Detailed_Predictions", index=False)
    print("\nОтчёт сохранён в benchmark_report.xlsx")