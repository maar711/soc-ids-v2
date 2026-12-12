# SOC IDS v2 — Model Output

النموذج جاهز للاستخدام من مكانين:

| الملف | الغرض |
|---|---|
| `soc_model_ensemble.joblib` | تحميل تلقائي بواسطة `app.py` |
| `soc_ids_v2/model.joblib` | الحزمة المستقلة مع كل المخرجات |

## أسرع طريقة للاستخدام

```bash
python predict.py --input soc_ids_v2/examples/sample_attack.csv --output predictions.csv
```

```python
from predict import SocIDSModel
model = SocIDSModel.load("soc_ids_v2/model.joblib")
print(model.predict_one({...}))
```

## الأداء عند العتبة الافتراضية 0.50

| المقياس | القيمة |
|---|---:|
| Accuracy | 98.68% |
| Precision | 86.30% |
| Recall | 99.51% |
| F1-Score | 92.44% |
| FPR | 1.39% |
| FNR | 0.49% |
| PR-AUC | 0.9918 |
| ROC-AUC | 0.9993 |

## المخرجات الكاملة

- `soc_ids_v2/README.md` — دليل الاستخدام.
- `soc_ids_v2/MODEL_CARD.md` — بطاقة النموذج والحدود.
- `soc_ids_v2/metrics.json` — كل المقاييس.
- `soc_ids_v2/thresholds.json` — عتبات FPR المختلفة.
- `soc_ids_v2/class_map.json` — الفئات والشدّة والإجراء المقترح.
- `soc_ids_v2/raw_input_schema.json` — حقول الإدخال.
- `soc_ids_v2/examples/` — أمثلة جاهزة.
- `reports/report.{txt,json,csv,html,pdf}` — تقارير جاهزة.

## ملاحظة

تم تدريب النسخة الحالية على عينة طبقية كبيرة (15M تدفق) بسبب حدود الذاكرة المتاحة.
البيانات الكاملة (39.6M) محفوظة في `cache/features.parquet` لإعادة التدريب على جهاز بذاكرة أكبر.
