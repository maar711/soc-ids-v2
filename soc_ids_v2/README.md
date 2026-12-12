# SOC IDS v2 — Clear, Production-Style Output

نموذج كشف تسلل شبكي على مستوى التدفق (NetFlow) مبني على **LightGBM**:

- **Binary model**: طبيعي مقابل هجوم.
- **Multiclass model**: تحديد نوع الهجوم من بين 12 فئة.
- **Isolation Forest**: طبقة مساعدة لاكتشاف الشذوذ غير المعروف (Zero-Day).

---

## 1) الاستخدام السريع

### CLI

```bash
python predict.py --input flows.csv --output predictions.csv
python predict.py --input flow.json --format json
python predict.py --input flows.csv --threshold 0.90 --output predictions.csv
```

`flows.csv` يجب أن يحتوي أعمدة الإدخال الخام:

```text
td, sa, da, sp, dp, pr,
_flag1, _flag2, _flag3, _flag4, _flag5, _flag6,
stos, ipkt, ibyt
```

يمكن استخدام `examples/feature_template.csv` كقالب.

### Python API

```python
from predict import SocIDSModel

model = SocIDSModel.load("soc_ids_v2/model.joblib")
result = model.predict_one({
    "td": "0.0", "sa": "10.0.0.1", "da": "10.0.0.2",
    "sp": "54321", "dp": "80", "pr": "TCP",
    "_flag1": ".", "_flag2": "A", "_flag3": "P",
    "_flag4": ".", "_flag5": "S", "_flag6": ".",
    "stos": "0", "ipkt": "5", "ibyt": "260",
})
print(result["attack_type_ar"], result["severity"])
```

### REST API (Flask app الحالي)

```http
POST /api/predict
Content-Type: application/json

{
  "threshold": 0.5,
  "features": {
    "td": "0.0", "sa": "10.0.0.1", "da": "10.0.0.2",
    "sp": "54321", "dp": "80", "pr": "TCP",
    "_flag1": ".", "_flag2": "A", "_flag3": "P",
    "_flag4": ".", "_flag5": "S", "_flag6": ".",
    "stos": "0", "ipkt": "5", "ibyt": "260"
  }
}
```

الاستجابة:

```json
{
  "is_attack": true,
  "attack_score": 0.9939,
  "attack_type": "tcp_w32_w",
  "attack_type_ar": "دودة W32/Blaster",
  "severity": "critical",
  "confidence": 1.0,
  "recommended_action": "عزل المنفذ 4444 وفحص المضيفين المصابين"
}
```

---

## 2) ملفات المخرج

| الملف | الوصف |
|---|---|
| `model.joblib` | الحزمة الكاملة (Binary + Multiclass + IsolationForest + schema + metrics) |
| `binary_model.txt` | نموذج LightGBM الثنائي بصيغة نصية محمولة |
| `multi_model.txt` | نموذج LightGBM متعدد الفئات بصيغة نصية محمولة |
| `iso_model.joblib` | نموذج Isolation Forest للشذوذ |
| `feature_schema.json` | تعريف خصائص النموذج |
| `raw_input_schema.json` | تعريف حقول الإدخال الخام للواجهة/الـ API |
| `model_feature_schema.json` | خصائص النموذج + الفئات + الأوصاف |
| `class_map.json` | أسماء الفئات والشدّة والإجراء المقترح |
| `thresholds.json` | العتبات المقترحة لمعدلات FPR مختلفة |
| `metrics.json` | مقاييس الأداء الكاملة |
| `predict.py` | CLI + Python API + class `SocIDSModel` |
| `verify.py` | اختبار تحقق شامل |
| `requirements.txt` | الاعتماديات المثبتة |
| `examples/` | ملفات أمثلة وتوقعات جاهزة |
| `reports/` | تقارير txt/json/csv/html/pdf |

---

## 3) العتبات المقترحة

| الهدف | العتبة | FPR | Recall |
|---|---:|---:|---:|
| متوازن (افتراضي) | **0.50** | 1.39% | 99.51% |
| FPR ≈ 1% | 0.6255 | 1.00% | 99.01% |
| FPR ≈ 5% | 0.0060 | 4.10% | 100% |
| FPR ≈ 0.1% (متحفظ) | 0.9876 | 0.10% | 87.49% |

العتبة الافتراضية في الحزمة: **0.50**.

---

## 4) التشغيل والتحقق

```bash
python verify.py
```

يجب أن يطبع `All verification checks passed.`

---

## 5) إعادة التدريب

```bash
python prepare_data.py            # يبني cache/features.parquet
python train_v2.py                # يدرب ويصدر الحزمة كاملة
python verify.py
```

أو من واجهة Flask: تبويب **إعادة التدريب**.

---

## 6) ملاحظات مهمة

- الأعمدة **64–82** في `allFlows.csv` تحتوي تسمية الهجوم حرفيًا، وتم استبعادها بالكامل.
- النموذج يعمل على مستوى التدفق فقط، ولا يرى محتوى الحمولة (Payload).
- بعض الفئات نادرة جدًا، ويجب مراجعة `metrics.json` لكل فئة.
- تم تدريب النسخة الحالية على عينة طبقية كبيرة (15M تدفق) بسبب حدود الذاكرة المتاحة (32GB RAM). يمكن إعادة التدريب على كامل 39.6M على جهاز بذاكرة أكبر.
