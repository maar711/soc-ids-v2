# SOC IDS v2 — Threat Intel Platform

منصة كشف تسلل شبكي على مستوى التدفق (NetFlow) مبنية على **LightGBM**، مع واجهة Flask عربية، وتقارير أمنية، وتكاملات SIEM / SOAR / XDR.

---

## ما الذي يفعله المشروع؟

- يقرأ سجلات تدفق الشبكة (NetFlow) ويصنفها إلى **طبيعي** أو **هجوم**.
- يحدد **نوع الهجوم** من بين 12 فئة.
- يوفّر **درجة خطر** وإجراءً مقترحًا لكل تنبيه.
- يقلل التنبيهات الكاذبة عبر ضبط عتبة القرار.
- يعرض لوحة تحكم مباشرة، وتقارير TXT/JSON/CSV/HTML/PDF.
- يوفّر واجهات CLI وPython وREST API.
- يتكامل مع Splunk, QRadar, Sentinel, Chronicle, Elastic, XSOAR, SOAR, Swimlane, CrowdStrike, Defender, SentinelOne.

---

## النتائج

### Binary Model — العتبة الافتراضية 0.50

| المقياس | القيمة |
|---|---:|
| Accuracy | 98.68% |
| Precision | 86.30% |
| Recall | 99.51% |
| F1-Score | 92.44% |
| Specificity | 98.61% |
| FPR | 1.39% |
| FNR | 0.49% |
| PR-AUC | 0.9918 |
| ROC-AUC | 0.9993 |

### نسبة اكتشاف كل هجوم

| الهجوم | الاكتشاف |
|---|---:|
| `tcp_syn_f` | 100.0% |
| `tcp_red_w` | 99.97% |
| `icmp_smf` | 99.62% |
| `udp_f` | 89.09% |
| `tcp_land` | 99.95% |
| `tcp_w32_w` | 100.0% |
| `icmp_f` | 99.72% |
| `http_f` | 84.07% |
| `tcp_udp_win_p` | 99.92% |
| `udp_reaper_w` | 98.72% |
| `smtp_b` | 95.30% |
| `udp_0` | 98.95% |

> التفاصيل الكاملة في [`soc_ids_v2/MODEL_CARD.md`](soc_ids_v2/MODEL_CARD.md) و[`soc_ids_v2/metrics.json`](soc_ids_v2/metrics.json).

---

## الفحص والتحقق

```bash
python verify.py
```

يجب أن تظهر النتيجة:

```text
All verification checks passed.
```

الفحص يغطي:
- عدم وجود أعمدة تسريب التسمية.
- تطابق عدد الخصائص.
- التنبؤ على عينات طبيعية وهجومية.
- `/api/status`, `/api/features`, `/api/predict`, `/api/metrics`, `/api/attack-stats`.
- `live_capture.analyze_flow`.
- `soc_integrations._predict_event`.

---

## التشغيل

### 1) تثبيت الاعتماديات

```bash
python -m pip install -r requirements.txt
```

### 2) تشغيل المنصة

```bash
python app.py
```

ثم افتح: `http://127.0.0.1:5000`

### 3) استخدام النموذج مباشرة

```bash
python predict.py --input soc_ids_v2/examples/sample_attack.csv --output predictions.csv
```

### 4) Python API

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

### 5) REST API

```http
POST /api/predict
Content-Type: application/json
```

```json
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

---

## الملفات الرئيسية

| الملف | الوصف |
|---|---|
| `app.py` | تطبيق Flask والواجهات |
| `features.py` | هندسة الخصائص والتنبؤ الموحد |
| `train_v2.py` | تدريب LightGBM Binary + Multiclass + IsolationForest |
| `prepare_data.py` | بناء cache من `allFlows.csv` |
| `predict.py` | CLI + Python API |
| `verify.py` | اختبار تحقق شامل |
| `live_capture.py` | التقاط وتحليل حركة الشبكة المباشرة |
| `soc_integrations.py` | تكاملات SIEM / SOAR / XDR |
| `report_generator.py` | توليد التقارير |
| `soc_model_ensemble.joblib` | النموذج المتوافق مع التطبيق |
| `soc_ids_v2/` | الحزمة المستقلة الكاملة |
| `reports/` | تقارير جاهزة |

---

## البيانات

- مجموعة البيانات الأصلية `allFlows.csv` (26.9GB، 39.6M تدفق) **غير مضمّنة** في المستودع بسبب الحجم.
- النموذج النهائي مدرَّب على عينة طبقية **15,013,678 تدفقًا** تشمل جميع الفئات.
- ملف cache الكامل محفوظ محليًا في `cache/features.parquet` لإعادة التدريب على جهاز بذاكرة أكبر.

---

## حدود النموذج

- يعمل على مستوى التدفق فقط، ولا يرى محتوى الحمولة (Payload).
- بعض الفئات نادرة جدًا، ونتائجها حساسة للعتبة.
- التقييم الزمني الحقيقي محدود لأن كل نوع هجوم يظهر في يوم واحد تقريبًا.
- `attack_score` درجة ترتيب وليست احتمالًا معايرًا.

---

## الترخيص

لم يتم تحديد ترخيص بعد. أضف ملف `LICENSE` قبل النشر العام إذا لزم الأمر.
