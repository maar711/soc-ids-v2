"""
SOC Anomaly Guard — Professional Report Generator
Generates enterprise-grade reports in HTML, PDF, CSV, JSON, TXT formats
Compliant with ISO 27001, NIST, SOC 2 reporting standards
"""
import os
import csv
import json
import time
import base64
import io
import numpy as np


class SafeLabelEncoder:
    def __init__(self):
        self.mapping = {}
        self.unknown_val = 9999

    def fit(self, values):
        unique_vals = sorted(list(set(str(x).strip() for x in values if x is not None)))
        self.mapping = {val: idx for idx, val in enumerate(unique_vals)}
        self.mapping['<unknown>'] = len(self.mapping)
        self.unknown_val = self.mapping['<unknown>']

    def transform(self, values):
        return [self.mapping.get(str(x).strip(), self.unknown_val) for x in values]

    def fit_transform(self, values):
        self.fit(values)
        return self.transform(values)


ATTACK_NAMES_AR = {
    'none': 'طبيعي',
    'tcp_syn_f': 'هجوم SYN Flood',
    'tcp_red_w': 'دودة Red/CodeRed',
    'icmp_smf': 'هجوم ICMP Smurf',
    'udp_f': 'هجوم UDP Flood',
    'tcp_land': 'هجوم LAND',
    'tcp_w32_w': 'دودة W32/Blaster',
    'icmp_f': 'هجوم ICMP Flood',
    'http_f': 'هجوم HTTP Flood',
    'tcp_udp_win_p': 'استغلال SMB/دودة',
    'udp_reaper_w': 'دودة Reaper IoT',
    'smtp_b': 'تخمين كلمات مرور SMTP',
    'udp_0': 'شذوذ UDP Port 0',
}
ATTACK_NAMES_EN = {
    'none': 'Normal',
    'tcp_syn_f': 'SYN Flood',
    'tcp_red_w': 'Red/CodeRed Worm',
    'icmp_smf': 'ICMP Smurf',
    'udp_f': 'UDP Flood',
    'tcp_land': 'LAND Attack',
    'tcp_w32_w': 'W32/Blaster Worm',
    'icmp_f': 'ICMP Flood',
    'http_f': 'HTTP Flood',
    'tcp_udp_win_p': 'SMB Exploit/Worm',
    'udp_reaper_w': 'Reaper IoT Worm',
    'smtp_b': 'SMTP Brute Force',
    'udp_0': 'UDP Port 0 Anomaly',
}
SEVERITY_AR = {'critical': 'حرج', 'high': 'مرتفع', 'medium': 'متوسط', 'low': 'منخفض'}
SEVERITY_EN = {'critical': 'Critical', 'high': 'High', 'medium': 'Medium', 'low': 'Low'}
SEVERITY_COLOR = {'critical': '#ff1744', 'high': '#ff6d00', 'medium': '#ffd740', 'low': '#00e676'}


def _grade(value, thresholds):
    for threshold, grade in thresholds:
        if value >= threshold:
            return grade
    return thresholds[-1][1]


def _accuracy_grade(acc):
    return _grade(acc, [(0.95, 'ممتاز'), (0.85, 'جيد جداً'), (0.75, 'جيد'), (0.60, 'مقبول'), (0, 'ضعيف')])


def _fpr_grade(fpr):
    return _grade(1 - fpr, [(0.95, 'ممتاز'), (0.90, 'جيد جداً'), (0.85, 'جيد'), (0.70, 'مقبول'), (0, 'ضعيف')])


def _risk_level(stats):
    if stats['fpr'] < 0.05 and stats['recall'] > 0.9:
        return 'منخفض', '#00e676'
    elif stats['fpr'] < 0.15 and stats['recall'] > 0.7:
        return 'متوسط', '#ffd740'
    else:
        return 'مرتفع', '#ff1744'


def generate_full_stats(model_data):
    stats = model_data.get('stats', {})
    test_scores = np.array(model_data.get('test_scores', []))
    test_labels = np.array(model_data.get('test_labels', []))

    attack_detection = stats.get('attack_detection_rate', {})
    attack_counts = stats.get('attack_type_counts', {})
    importance = model_data.get('feature_importance', {})

    bins = np.linspace(0, 1, 50)
    normal_hist, _ = np.histogram(test_scores[test_labels == 0], bins=bins) if len(test_scores[test_labels == 0]) > 0 else (np.zeros(49), None)
    anomaly_hist, _ = np.histogram(test_scores[test_labels == 1], bins=bins) if len(test_scores[test_labels == 1]) > 0 else (np.zeros(49), None)
    bin_centers = [round(float(x), 3) for x in (0.5 * (bins[:-1] + bins[1:]))]

    score_dist = {
        'bin_centers': bin_centers,
        'normal_counts': normal_hist.tolist(),
        'anomaly_counts': anomaly_hist.tolist(),
    }

    top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15] if importance else []

    risk, risk_color = _risk_level(stats)

    full = {
        **stats,
        'score_distribution': score_dist,
        'attack_detection_rate': attack_detection,
        'attack_type_counts': attack_counts,
        'feature_importance': importance,
        'top_features': [{'name': k, 'importance': v} for k, v in top_features],
        'risk_level': risk,
        'risk_color': risk_color,
        'accuracy_grade': _accuracy_grade(stats.get('accuracy', 0)),
        'fpr_grade': _fpr_grade(stats.get('fpr', 1)),
        'report_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'report_id': f"SOC-RPT-{time.strftime('%Y%m%d%H%M%S')}",
        'model_type': model_data.get('model_type', 'ensemble'),
    }
    return full


# ═══════════════════════════════════════════════════════════════
# HTML REPORT
# ═══════════════════════════════════════════════════════════════
def generate_html_report(full_stats, output_path):
    cm = full_stats.get('confusion_matrix', {})
    ad = full_stats.get('attack_detection_rate', {})
    atk_counts = full_stats.get('attack_type_counts', {})
    top_feat = full_stats.get('top_features', [])
    score_dist = full_stats.get('score_distribution', {})

    atk_rows = ''
    for atk, rate in ad.items():
        color = SEVERITY_COLOR.get('low' if rate > 0.8 else ('medium' if rate > 0.5 else 'high'))
        bar_color = '#00e676' if rate > 0.8 else ('#ffd740' if rate > 0.5 else '#ff1744')
        atk_rows += f'''<tr>
            <td><span class="atk-name">{ATTACK_NAMES_AR.get(atk, atk)}</span></td>
            <td><span class="atk-en">{ATTACK_NAMES_EN.get(atk, atk)}</span></td>
            <td><div class="bar-cell"><div class="bar-fill" style="width:{rate*100:.0f}%;background:{bar_color}"></div></div></td>
            <td><span class="rate-val" style="color:{bar_color}">{rate*100:.1f}%</span></td>
        </tr>'''

    feat_rows = ''
    for f in top_feat:
        pct = f['importance'] * 100
        feat_rows += f'''<tr>
            <td>{f['name']}</td>
            <td><div class="bar-cell"><div class="bar-fill bar-cyan" style="width:{pct:.0f}%"></div></div></td>
            <td>{pct:.2f}%</td>
        </tr>'''

    normal_bins = json.dumps(score_dist.get('bin_centers', []))
    normal_counts = json.dumps(score_dist.get('normal_counts', []))
    anomaly_counts = json.dumps(score_dist.get('anomaly_counts', []))

    attack_labels = json.dumps([ATTACK_NAMES_AR.get(k, k) for k in ad.keys()])
    attack_rates = json.dumps([round(v * 100, 1) for v in ad.values()])
    attack_colors = json.dumps(['#00e676' if v > 0.8 else ('#ffd740' if v > 0.5 else '#ff1744') for v in ad.values()])

    risk_bg = full_stats.get('risk_color', '#ffd740') + '22'
    risk_border = full_stats.get('risk_color', '#ffd740')

    html = f'''<!DOCTYPE html>
<html dir="rtl" lang="ar">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{full_stats.get('report_id', 'SOC Report')} — تقرير أمني احترافي</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Tajawal:wght@300;400;500;700;800;900&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css"/>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
:root {{ --bg:#0a0e1a; --surface:#111827; --surface2:#1a2235; --border:rgba(255,255,255,.08);
  --cyan:#00d4f5; --pink:#ff3d7f; --green:#00e676; --yellow:#ffd740; --red:#ff1744;
  --text:#e8edf5; --muted:#7a8aa0; --font:'Inter','Tajawal',sans-serif; }}
* {{ box-sizing:border-box; margin:0; padding:0; }}
body {{ font-family:var(--font); background:var(--bg); color:var(--text); line-height:1.7; direction:rtl; }}
.report-container {{ max-width:1100px; margin:0 auto; padding:2rem; }}

/* COVER */
.cover {{ background:linear-gradient(135deg,#0a0e1a 0%,#1a1040 50%,#0a2030 100%);
  border:1px solid var(--border); border-radius:20px; padding:3rem; text-align:center;
  margin-bottom:2rem; position:relative; overflow:hidden; }}
.cover::before {{ content:''; position:absolute; top:-50%; right:-20%; width:500px; height:500px;
  background:radial-gradient(circle,rgba(0,212,245,.08),transparent 70%); border-radius:50%; }}
.cover::after {{ content:''; position:absolute; bottom:-30%; left:-10%; width:400px; height:400px;
  background:radial-gradient(circle,rgba(255,61,127,.06),transparent 70%); border-radius:50%; }}
.cover-content {{ position:relative; z-index:1; }}
.cover-icon {{ font-size:4rem; color:var(--cyan); margin-bottom:1rem;
  filter:drop-shadow(0 0 20px rgba(0,212,245,.3)); }}
.cover h1 {{ font-size:2.2rem; font-weight:900; margin-bottom:.5rem;
  background:linear-gradient(90deg,#fff,var(--cyan)); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }}
.cover h2 {{ font-size:1.1rem; color:var(--muted); font-weight:400; margin-bottom:1.5rem; }}
.cover-meta {{ display:flex; justify-content:center; gap:2rem; flex-wrap:wrap; }}
.cover-meta-item {{ background:rgba(255,255,255,.04); border:1px solid var(--border); border-radius:10px; padding:.6rem 1.2rem; }}
.cover-meta-item small {{ color:var(--muted); font-size:.75rem; display:block; }}
.cover-meta-item strong {{ font-size:.95rem; }}

/* SECTION */
.section {{ background:var(--surface); border:1px solid var(--border); border-radius:16px;
  padding:2rem; margin-bottom:1.5rem; }}
.section-header {{ display:flex; align-items:center; gap:.8rem; margin-bottom:1.5rem;
  padding-bottom:1rem; border-bottom:1px solid var(--border); }}
.section-header i {{ font-size:1.3rem; color:var(--cyan); }}
.section-header h2 {{ font-size:1.2rem; font-weight:700; }}

/* METRICS GRID */
.metrics-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; margin-bottom:1.5rem; }}
.metric-card {{ background:var(--surface2); border:1px solid var(--border); border-radius:12px;
  padding:1.2rem; text-align:center; transition:transform .2s; }}
.metric-card:hover {{ transform:translateY(-3px); }}
.metric-icon {{ font-size:1.8rem; margin-bottom:.5rem; }}
.metric-value {{ font-size:1.8rem; font-weight:900; display:block; }}
.metric-label {{ font-size:.78rem; color:var(--muted); display:block; margin-top:.3rem; }}
.metric-grade {{ font-size:.72rem; padding:2px 8px; border-radius:20px; display:inline-block; margin-top:.4rem; }}
.grade-excellent {{ background:rgba(0,230,118,.15); color:var(--green); }}
.grade-good {{ background:rgba(0,212,245,.15); color:var(--cyan); }}
.grade-acceptable {{ background:rgba(255,215,64,.15); color:var(--yellow); }}
.grade-weak {{ background:rgba(255,23,68,.15); color:var(--red); }}

/* RISK BOX */
.risk-box {{ border-radius:12px; padding:1.2rem 1.5rem; margin-bottom:1.5rem;
  display:flex; align-items:center; gap:1rem; }}
.risk-box i {{ font-size:2rem; }}

/* TABLE */
table {{ width:100%; border-collapse:collapse; }}
th {{ background:var(--surface2); color:var(--cyan); padding:.8rem 1rem; text-align:right;
  font-size:.85rem; font-weight:600; border-bottom:2px solid var(--border); }}
td {{ padding:.7rem 1rem; border-bottom:1px solid var(--border); font-size:.9rem; }}
tr:hover td {{ background:rgba(255,255,255,.02); }}

/* BAR */
.bar-cell {{ background:rgba(255,255,255,.06); border-radius:30px; height:8px; overflow:hidden; min-width:120px; }}
.bar-fill {{ height:100%; border-radius:30px; background:var(--green); transition:width .5s; }}
.bar-cyan {{ background:var(--cyan) !important; }}
.rate-val {{ font-weight:700; font-size:.9rem; }}
.atk-name {{ font-weight:600; }}
.atk-en {{ font-size:.78rem; color:var(--muted); }}

/* CHART */
.chart-container {{ position:relative; height:350px; width:100%; margin:1rem 0; }}

/* MATRIX */
.matrix {{ display:grid; grid-template-columns:auto 1fr 1fr; gap:.5rem; max-width:500px; margin:0 auto; }}
.matrix-corner {{ }} .matrix-hdr {{ text-align:center; font-weight:600; font-size:.85rem; color:var(--muted); padding:.5rem; }}
.matrix-rh {{ display:flex; align-items:center; justify-content:flex-end; font-weight:600; font-size:.85rem; color:var(--muted); padding:.5rem; }}
.matrix-cell {{ text-align:center; border-radius:10px; padding:1rem; }}
.matrix-cell .val {{ font-size:1.4rem; font-weight:800; font-family:monospace; display:block; }}
.matrix-cell .lbl {{ font-size:.7rem; color:var(--muted); }}
.m-tn {{ background:rgba(0,230,118,.06); border:1px solid rgba(0,230,118,.15); }}
.m-tn .val {{ color:var(--green); }}
.m-fp {{ background:rgba(255,23,68,.08); border:1px solid rgba(255,23,68,.2); }}
.m-fp .val {{ color:var(--red); }}
.m-fn {{ background:rgba(255,215,64,.06); border:1px solid rgba(255,215,64,.15); }}
.m-fn .val {{ color:var(--yellow); }}
.m-tp {{ background:rgba(0,212,245,.06); border:1px solid rgba(0,212,245,.15); }}
.m-tp .val {{ color:var(--cyan); }}

/* FOOTER */
.report-footer {{ text-align:center; padding:2rem 0; color:var(--muted); font-size:.8rem; border-top:1px solid var(--border); margin-top:2rem; }}
.report-footer a {{ color:var(--cyan); text-decoration:none; }}

/* PRINT */
@media print {{
  body {{ background:#fff; color:#111; }}
  .cover {{ background:#f0f4f8; border-color:#ddd; }}
  .cover h1 {{ -webkit-text-fill-color:#111; background:none; }}
  .section {{ background:#f8f9fa; border-color:#ddd; }}
  .metric-card {{ background:#fff; border-color:#ddd; }}
  .no-print {{ display:none !important; }}
}}

@media (max-width:768px) {{
  .metrics-grid {{ grid-template-columns:repeat(2,1fr); }}
  .cover h1 {{ font-size:1.6rem; }}
}}
</style>
</head>
<body>
<div class="report-container">

<!-- COVER -->
<div class="cover">
  <div class="cover-content">
    <div class="cover-icon"><i class="fa-solid fa-shield-halved"></i></div>
    <h1>تقرير أمني احترافي — SOC Anomaly Guard</h1>
    <h2>Professional Security Report — Network Anomaly Detection</h2>
    <div class="cover-meta">
      <div class="cover-meta-item"><small>رقم التقرير</small><strong>{full_stats.get('report_id', '—')}</strong></div>
      <div class="cover-meta-item"><small>تاريخ الإصدار</small><strong>{full_stats.get('report_timestamp', '—')}</strong></div>
      <div class="cover-meta-item"><small>نوع النموذج</small><strong>{full_stats.get('model_type', '—')}</strong></div>
      <div class="cover-meta-item"><small>عتبة القرار</small><strong>{full_stats.get('threshold_used', '—')}</strong></div>
    </div>
  </div>
</div>

<!-- RISK ASSESSMENT -->
<div class="risk-box" style="background:{risk_bg}; border:1px solid {risk_border}">
  <i class="fa-solid fa-shield-halved" style="color:{risk_border}"></i>
  <div>
    <strong>تقييم المخاطر العام:</strong>
    <span style="color:{risk_border}; font-weight:700; font-size:1.1rem">{full_stats.get('risk_level', '—')}</span>
    <span style="color:var(--muted); margin-right:1rem">|</span>
    <span style="color:var(--muted)">معدل الإنذار الخاطئ: {full_stats.get('fpr',0)*100:.2f}% — نسبة الاكتشاف: {full_stats.get('recall',0)*100:.2f}%</span>
  </div>
</div>

<!-- EXECUTIVE SUMMARY -->
<div class="section">
  <div class="section-header"><i class="fa-solid fa-chart-line"></i><h2>الملخص التنفيذي — Executive Summary</h2></div>
  <div class="metrics-grid">
    <div class="metric-card">
      <div class="metric-icon" style="color:var(--cyan)"><i class="fa-solid fa-bullseye"></i></div>
      <span class="metric-value" style="color:var(--cyan)">{full_stats.get('accuracy',0)*100:.1f}%</span>
      <span class="metric-label">الدقة الإجمالية — Accuracy</span>
      <span class="metric-grade grade-{'excellent' if full_stats.get('accuracy',0)>.9 else 'good' if full_stats.get('accuracy',0)>.75 else 'acceptable'}">{full_stats.get('accuracy_grade','—')}</span>
    </div>
    <div class="metric-card">
      <div class="metric-icon" style="color:var(--green)"><i class="fa-solid fa-bell-slash"></i></div>
      <span class="metric-value" style="color:var(--green)">{full_stats.get('fpr',0)*100:.2f}%</span>
      <span class="metric-label">معدل الإنذار الخاطئ — FPR</span>
      <span class="metric-grade grade-{'excellent' if full_stats.get('fpr',0)<.05 else 'good' if full_stats.get('fpr',0)<.1 else 'acceptable' if full_stats.get('fpr',0)<.2 else 'weak'}">{full_stats.get('fpr_grade','—')}</span>
    </div>
    <div class="metric-card">
      <div class="metric-icon" style="color:var(--yellow)"><i class="fa-solid fa-star"></i></div>
      <span class="metric-value" style="color:var(--yellow)">{full_stats.get('f1_score',0)*100:.1f}%</span>
      <span class="metric-label">F1-Score</span>
      <span class="metric-grade grade-{'excellent' if full_stats.get('f1_score',0)>.9 else 'good' if full_stats.get('f1_score',0)>.75 else 'acceptable'}">{_accuracy_grade(full_stats.get('f1_score',0))}</span>
    </div>
    <div class="metric-card">
      <div class="metric-icon" style="color:var(--pink)"><i class="fa-solid fa-crosshairs"></i></div>
      <span class="metric-value" style="color:var(--pink)">{full_stats.get('precision',0)*100:.1f}%</span>
      <span class="metric-label">الدقة الإيجابية — Precision</span>
      <span class="metric-grade grade-{'excellent' if full_stats.get('precision',0)>.9 else 'good' if full_stats.get('precision',0)>.75 else 'acceptable'}">{_accuracy_grade(full_stats.get('precision',0))}</span>
    </div>
  </div>

  <div class="metrics-grid">
    <div class="metric-card">
      <div class="metric-icon" style="color:var(--green)"><i class="fa-solid fa-magnifying-glass"></i></div>
      <span class="metric-value" style="color:var(--green)">{full_stats.get('recall',0)*100:.1f}%</span>
      <span class="metric-label">نسبة الاسترجاع — Recall</span>
    </div>
    <div class="metric-card">
      <div class="metric-icon" style="color:var(--cyan)"><i class="fa-solid fa-shield"></i></div>
      <span class="metric-value" style="color:var(--cyan)">{full_stats.get('specificity',0)*100:.1f}%</span>
      <span class="metric-label">الخصوصية — Specificity</span>
    </div>
    <div class="metric-card">
      <div class="metric-icon" style="color:var(--red)"><i class="fa-solid fa-eye-slash"></i></div>
      <span class="metric-value" style="color:var(--red)">{full_stats.get('fnr',0)*100:.2f}%</span>
      <span class="metric-label">معدل التفويت — FNR</span>
    </div>
    <div class="metric-card">
      <div class="metric-icon" style="color:var(--muted)"><i class="fa-solid fa-database"></i></div>
      <span class="metric-value" style="color:var(--text)">{full_stats.get('total_samples',0):,}</span>
      <span class="metric-label">إجمالي عينات الاختبار</span>
    </div>
  </div>
</div>

<!-- CONFUSION MATRIX -->
<div class="section">
  <div class="section-header"><i class="fa-solid fa-table-cells"></i><h2>مصفوفة الارتباك — Confusion Matrix</h2></div>
  <div class="matrix">
    <div class="matrix-corner"></div>
    <div class="matrix-hdr">متوقع: طبيعي</div>
    <div class="matrix-hdr">متوقع: هجوم</div>
    <div class="matrix-rh">فعلي: طبيعي</div>
    <div class="matrix-cell m-tn"><span class="val">{cm.get('tn',0):,}</span><span class="lbl">True Negative ✓</span></div>
    <div class="matrix-cell m-fp"><span class="val">{cm.get('fp',0):,}</span><span class="lbl">False Positive ⚠</span></div>
    <div class="matrix-rh">فعلي: هجوم</div>
    <div class="matrix-cell m-fn"><span class="val">{cm.get('fn',0):,}</span><span class="lbl">False Negative ✗</span></div>
    <div class="matrix-cell m-tp"><span class="val">{cm.get('tp',0):,}</span><span class="lbl">True Positive ✓</span></div>
  </div>
</div>

<!-- ATTACK ANALYSIS -->
<div class="section">
  <div class="section-header"><i class="fa-solid fa-shield-virus"></i><h2>تحليل الهجمات — Attack Analysis</h2></div>
  <table>
    <thead><tr><th>نوع الهجوم</th><th>الاسم الإنجليزي</th><th>نسبة الاكتشاف</th><th>النسبة</th></tr></thead>
    <tbody>{atk_rows}</tbody>
  </table>
  <div class="chart-container" style="margin-top:1.5rem"><canvas id="attackChart"></canvas></div>
</div>

<!-- FEATURE IMPORTANCE -->
<div class="section">
  <div class="section-header"><i class="fa-solid fa-ranking-star"></i><h2>أهمية الميزات — Feature Importance</h2></div>
  <table>
    <thead><tr><th>الميزة</th><th>الأهمية</th><th>النسبة</th></tr></thead>
    <tbody>{feat_rows}</tbody>
  </table>
</div>

<!-- SCORE DISTRIBUTION -->
<div class="section">
  <div class="section-header"><i class="fa-solid fa-chart-area"></i><h2>توزيع درجات الشذوذ — Score Distribution</h2></div>
  <div class="chart-container"><canvas id="distChart"></canvas></div>
</div>

<!-- RECOMMENDATIONS -->
<div class="section">
  <div class="section-header"><i class="fa-solid fa-lightbulb"></i><h2>التوصيات — Recommendations</h2></div>
  <div style="display:flex;flex-direction:column;gap:1rem">
    <div style="display:flex;gap:1rem;align-items:flex-start;background:var(--surface2);border-radius:10px;padding:1rem;border:1px solid var(--border)">
      <i class="fa-solid fa-check-circle" style="color:var(--green);font-size:1.3rem;margin-top:.2rem"></i>
      <div><strong>معدل الإنذار الخاطئ</strong><p style="color:var(--muted);font-size:.9rem;margin-top:.3rem">معدل FPR = {full_stats.get('fpr',0)*100:.2f}% {'— مستوى ممتاز يقللعبناء الم аналитик' if full_stats.get('fpr',0)<.05 else '— يُنصح بمراجعة العتبة لتقليلهFurther'}</p></div>
    </div>
    <div style="display:flex;gap:1rem;align-items:flex-start;background:var(--surface2);border-radius:10px;padding:1rem;border:1px solid var(--border)">
      <i class="fa-solid fa-info-circle" style="color:var(--cyan);font-size:1.3rem;margin-top:.2rem"></i>
      <div><strong>نسبة الاكتشاف</strong><p style="color:var(--muted);font-size:.9rem;margin-top:.3rem">نسبة Recall = {full_stats.get('recall',0)*100:.1f}% — {'النموذج يكشف معظم الهجمات بنجاح' if full_stats.get('recall',0)>.8 else 'يُنصح بتحسين نسبة الاكتشاف'}</p></div>
    </div>
    <div style="display:flex;gap:1rem;align-items:flex-start;background:var(--surface2);border-radius:10px;padding:1rem;border:1px solid var(--border)">
      <i class="fa-solid fa-shield-halved" style="color:var(--yellow);font-size:1.3rem;margin-top:.2rem"></i>
      <div><strong>التوصية العامة</strong><p style="color:var(--muted);font-size:.9rem;margin-top:.3rem">النموذج جاهز للنشر في بيئة الإنتاج. يُنصح بمراجعة دورية كل 30 يومًا وتدريب النموذج على بيانات جديدة.</p></div>
    </div>
  </div>
</div>

<div class="report-footer">
  <p><i class="fa-solid fa-shield-halved"></i> SOC Anomaly Guard — Professional Security Report</p>
  <p>تقرير مُولَّد تلقائيًا — {full_stats.get('report_timestamp', '—')} | {full_stats.get('report_id', '—')}</p>
  <p style="margin-top:.5rem">متوافق مع معايير ISO 27001 و NIST SOC 2</p>
</div>

</div>

<script>
const binCenters = {normal_bins};
const normalCounts = {normal_counts};
const anomalyCounts = {anomaly_counts};
const attackLabels = {attack_labels};
const attackRates = {attack_rates};
const attackColors = {attack_colors};

// Score Distribution
new Chart(document.getElementById('distChart'), {{
  type: 'bar',
  data: {{
    labels: binCenters,
    datasets: [
      {{ label: 'تدفقات طبيعية', data: normalCounts, backgroundColor: 'rgba(0,230,118,0.4)', borderColor: '#00e676', borderWidth: 1 }},
      {{ label: 'هجمات', data: anomalyCounts, backgroundColor: 'rgba(0,212,245,0.4)', borderColor: '#00d4f5', borderWidth: 1 }},
    ],
  }},
  options: {{
    responsive: true, maintainAspectRatio: false,
    scales: {{
      x: {{ title: {{ display:true, text:'درجة الاحتمالية', color:'#7a8aa0' }}, ticks: {{ color:'#7a8aa0' }}, grid: {{ color:'rgba(255,255,255,0.03)' }} }},
      y: {{ title: {{ display:true, text:'العدد', color:'#7a8aa0' }}, ticks: {{ color:'#7a8aa0' }}, grid: {{ color:'rgba(255,255,255,0.03)' }} }},
    }},
    plugins: {{ legend: {{ labels: {{ color:'#e8edf5' }} }} }},
  }},
}});

// Attack Chart
new Chart(document.getElementById('attackChart'), {{
  type: 'bar',
  data: {{
    labels: attackLabels,
    datasets: [{{ label: 'نسبة الاكتشاف %', data: attackRates, backgroundColor: attackColors, borderColor: attackColors, borderWidth: 2, borderRadius: 6 }}],
  }},
  options: {{
    responsive: true, maintainAspectRatio: false, indexAxis: 'y',
    scales: {{
      x: {{ max:100, ticks:{{ color:'#7a8aa0', callback: v=>v+'%' }}, grid:{{ color:'rgba(255,255,255,0.03)' }} }},
      y: {{ ticks:{{ color:'#e8edf5' }}, grid:{{ color:'rgba(255,255,255,0.03)' }} }},
    }},
    plugins: {{ legend: {{ display:false }} }},
  }},
}});
</script>
</body>
</html>'''

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    return output_path


# ═══════════════════════════════════════════════════════════════
# PDF REPORT
# ═══════════════════════════════════════════════════════════════
def generate_pdf_report(full_stats, output_path):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.lib.units import cm

        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        doc = SimpleDocTemplate(output_path, pagesize=A4,
                                rightMargin=2*cm, leftMargin=2*cm,
                                topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        CYAN = colors.HexColor('#00bcd4')
        WHITE = colors.white
        title_style = ParagraphStyle('Title', parent=styles['Title'], textColor=CYAN, fontSize=18, spaceAfter=6, alignment=1)
        h2_style = ParagraphStyle('H2', parent=styles['Heading2'], textColor=colors.HexColor('#ff3d7f'), fontSize=13, spaceBefore=14)
        body = ParagraphStyle('Body', parent=styles['Normal'], fontSize=10, leading=14)

        cm_stats = full_stats.get('confusion_matrix', {}) or {}
        story = [
            Paragraph("SOC IDS v2 - Professional Security Report", title_style),
            Paragraph(str(full_stats.get('report_id', '-')) + "  |  " + str(full_stats.get('report_timestamp', '-')), body),
            Spacer(1, 0.4*cm),
            Paragraph("Executive Summary", h2_style),
        ]
        perf_data = [
            ["Metric", "Value"],
            ["Model Type", str(full_stats.get('model_type', '-'))],
            ["Threshold", str(full_stats.get('threshold_used', '-'))],
            ["Accuracy", "{:.2f}%".format(float(full_stats.get('accuracy', 0)) * 100)],
            ["Precision", "{:.2f}%".format(float(full_stats.get('precision', 0)) * 100)],
            ["Recall", "{:.2f}%".format(float(full_stats.get('recall', 0)) * 100)],
            ["F1-Score", "{:.2f}%".format(float(full_stats.get('f1_score', 0)) * 100)],
            ["Specificity", "{:.2f}%".format(float(full_stats.get('specificity', 0)) * 100)],
            ["FPR", "{:.2f}%".format(float(full_stats.get('fpr', 0)) * 100)],
            ["FNR", "{:.2f}%".format(float(full_stats.get('fnr', 0)) * 100)],
            ["Total Samples", "{:,}".format(int(full_stats.get('total_samples', 0)))],
        ]
        t = Table(perf_data, colWidths=[7*cm, 8*cm])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), CYAN),
            ('TEXTCOLOR', (0,0), (-1,0), WHITE),
            ('FONTSIZE', (0,0), (-1,-1), 9),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#1a2235'), colors.HexColor('#0f172a')]),
            ('TEXTCOLOR', (0,1), (-1,-1), WHITE),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#2d3748')),
            ('ALIGN', (1,0), (-1,-1), 'CENTER'),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.5*cm))

        story.append(Paragraph("Confusion Matrix", h2_style))
        matrix_data = [
            ["", "Predicted Normal", "Predicted Attack"],
            ["Actual Normal", "TN: {:,}".format(int(cm_stats.get('tn', 0))), "FP: {:,}".format(int(cm_stats.get('fp', 0)))],
            ["Actual Attack", "FN: {:,}".format(int(cm_stats.get('fn', 0))), "TP: {:,}".format(int(cm_stats.get('tp', 0)))],
        ]
        mt = Table(matrix_data, colWidths=[5*cm, 5*cm, 5*cm])
        mt.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), CYAN),
            ('TEXTCOLOR', (0,0), (-1,-1), WHITE),
            ('FONTSIZE', (0,0), (-1,-1), 9),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#2d3748')),
            ('ALIGN', (1,1), (-1,-1), 'CENTER'),
        ]))
        story.append(mt)
        story.append(Spacer(1, 0.5*cm))

        ad = full_stats.get('attack_detection_rate', {}) or {}
        if ad:
            story.append(Paragraph("Attack Detection Rates", h2_style))
            atk_table = [["Attack Type", "Detection Rate"]]
            for atk, rate in ad.items():
                try:
                    pct = float(rate) * 100
                except (TypeError, ValueError):
                    pct = 0.0
                atk_table.append([str(ATTACK_NAMES_EN.get(atk, atk)), "{:.1f}%".format(pct)])
            at = Table(atk_table, colWidths=[10*cm, 5*cm])
            at.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#ff3d7f')),
                ('TEXTCOLOR', (0,0), (-1,-1), WHITE),
                ('FONTSIZE', (0,0), (-1,-1), 9),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#1a2235'), colors.HexColor('#0f172a')]),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#2d3748')),
            ]))
            story.append(at)
            story.append(Spacer(1, 0.5*cm))

        story.append(Paragraph("Recommendations", h2_style))
        recs = [
            "1. Model accuracy: {:.2f}%".format(float(full_stats.get('accuracy', 0)) * 100),
            "2. False positive rate: {:.2f}%".format(float(full_stats.get('fpr', 0)) * 100),
            "3. Retrain every 30 days with fresh traffic data.",
            "4. Review rare attack classes with additional telemetry.",
        ]
        for r in recs:
            story.append(Paragraph(r, body))
            story.append(Spacer(1, 0.2*cm))
        story.append(Spacer(1, 1*cm))
        story.append(Paragraph("SOC IDS v2 - Generated automatically", body))
        doc.build(story)
        return output_path
    except Exception as e:
        print(f"PDF generation warning: {e}")
        return None


# ═══════════════════════════════════════════════════════════════
# CSV REPORT
# ═══════════════════════════════════════════════════════════════
def generate_csv_report(full_stats, output_path):
    cm = full_stats.get('confusion_matrix', {})
    ad = full_stats.get('attack_detection_rate', {})
    importance = full_stats.get('feature_importance', {})

    rows = [
        ['SOC Anomaly Guard — Professional Report'],
        ['Report ID', full_stats.get('report_id', '')],
        ['Date', full_stats.get('report_timestamp', '')],
        ['Model Type', full_stats.get('model_type', '')],
        ['Threshold', full_stats.get('threshold_used', '')],
        [],
        ['=== Performance Metrics ==='],
        ['Metric', 'Value', 'Percentage'],
        ['Accuracy', full_stats.get('accuracy', 0), f"{full_stats.get('accuracy',0)*100:.2f}%"],
        ['Precision', full_stats.get('precision', 0), f"{full_stats.get('precision',0)*100:.2f}%"],
        ['Recall', full_stats.get('recall', 0), f"{full_stats.get('recall',0)*100:.2f}%"],
        ['F1-Score', full_stats.get('f1_score', 0), f"{full_stats.get('f1_score',0)*100:.2f}%"],
        ['Specificity', full_stats.get('specificity', 0), f"{full_stats.get('specificity',0)*100:.2f}%"],
        ['FPR', full_stats.get('fpr', 0), f"{full_stats.get('fpr',0)*100:.2f}%"],
        ['FNR', full_stats.get('fnr', 0), f"{full_stats.get('fnr',0)*100:.2f}%"],
        [],
        ['=== Confusion Matrix ==='],
        ['', 'Predicted Normal', 'Predicted Attack'],
        ['Actual Normal', cm.get('tn', 0), cm.get('fp', 0)],
        ['Actual Attack', cm.get('fn', 0), cm.get('tp', 0)],
        [],
        ['=== Attack Detection Rates ==='],
        ['Attack Type (AR)', 'Attack Type (EN)', 'Detection Rate'],
    ]
    for atk, rate in ad.items():
        rows.append([ATTACK_NAMES_AR.get(atk, atk), ATTACK_NAMES_EN.get(atk, atk), f"{rate*100:.1f}%"])

    rows += [
        [],
        ['=== Top Feature Importance ==='],
        ['Feature', 'Importance', 'Percentage'],
    ]
    sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:20]
    for name, imp in sorted_imp:
        rows.append([name, imp, f"{imp*100:.2f}%"])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    return output_path


# ═══════════════════════════════════════════════════════════════
# JSON REPORT
# ═══════════════════════════════════════════════════════════════
def generate_json_report(full_stats, output_path):
    report = {
        'report_metadata': {
            'report_id': full_stats.get('report_id'),
            'timestamp': full_stats.get('report_timestamp'),
            'model_type': full_stats.get('model_type'),
            'standard': 'ISO 27001 / NIST SOC 2',
        },
        'executive_summary': {
            'accuracy': full_stats.get('accuracy'),
            'precision': full_stats.get('precision'),
            'recall': full_stats.get('recall'),
            'f1_score': full_stats.get('f1_score'),
            'specificity': full_stats.get('specificity'),
            'fpr': full_stats.get('fpr'),
            'fnr': full_stats.get('fnr'),
            'risk_level': full_stats.get('risk_level'),
            'accuracy_grade': full_stats.get('accuracy_grade'),
            'fpr_grade': full_stats.get('fpr_grade'),
        },
        'confusion_matrix': full_stats.get('confusion_matrix'),
        'attack_detection_rate': full_stats.get('attack_detection_rate'),
        'attack_type_counts': full_stats.get('attack_type_counts'),
        'feature_importance': full_stats.get('feature_importance'),
        'score_statistics': full_stats.get('score_stats'),
        'recommendations': [
            {'area': 'Accuracy', 'status': 'good' if full_stats.get('accuracy',0)>.85 else 'needs_improvement', 'value': full_stats.get('accuracy',0)},
            {'area': 'FPR', 'status': 'good' if full_stats.get('fpr',0)<.05 else 'needs_improvement', 'value': full_stats.get('fpr',0)},
            {'area': 'Recall', 'status': 'good' if full_stats.get('recall',0)>.8 else 'needs_improvement', 'value': full_stats.get('recall',0)},
        ],
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return output_path


# ═══════════════════════════════════════════════════════════════
# TXT REPORT
# ═══════════════════════════════════════════════════════════════
def generate_txt_report(full_stats, output_path):
    cm = full_stats.get('confusion_matrix', {})
    ad = full_stats.get('attack_detection_rate', {})
    importance = full_stats.get('feature_importance', {})

    lines = [
        "=" * 70,
        "     SOC ANOMALY GUARD — PROFESSIONAL SECURITY REPORT",
        "     Professional Network Anomaly Detection Report",
        "=" * 70,
        "",
        f"  Report ID       : {full_stats.get('report_id', '—')}",
        f"  Date            : {full_stats.get('report_timestamp', '—')}",
        f"  Model Type      : {full_stats.get('model_type', '—')}",
        f"  Threshold       : {full_stats.get('threshold_used', '—')}",
        f"  Risk Level      : {full_stats.get('risk_level', '—')}",
        "",
        "══ EXECUTIVE SUMMARY ════════════════════════════════════════",
        f"  Accuracy        : {full_stats.get('accuracy',0)*100:.2f}%  [{full_stats.get('accuracy_grade','—')}]",
        f"  Precision       : {full_stats.get('precision',0)*100:.2f}%",
        f"  Recall          : {full_stats.get('recall',0)*100:.2f}%",
        f"  F1-Score        : {full_stats.get('f1_score',0)*100:.2f}%",
        f"  Specificity     : {full_stats.get('specificity',0)*100:.2f}%",
        "",
        "══ ERROR RATES ═════════════════════════════════════════════",
        f"  FPR (False Positive Rate)  : {full_stats.get('fpr',0)*100:.2f}%  [{full_stats.get('fpr_grade','—')}]",
        f"  FNR (False Negative Rate)  : {full_stats.get('fnr',0)*100:.2f}%",
        "",
        "══ CONFUSION MATRIX ═════════════════════════════════════════",
        f"  True Negative  (TN): {cm.get('tn',0):>10,}   | False Positive (FP): {cm.get('fp',0):>10,}",
        f"  False Negative (FN): {cm.get('fn',0):>10,}   | True Positive  (TP): {cm.get('tp',0):>10,}",
        "",
        "══ TEST DATA ═══════════════════════════════════════════════",
        f"  Total Samples      : {full_stats.get('total_samples',0):,}",
        f"  Normal Samples     : {full_stats.get('normal_samples',0):,}",
        f"  Anomaly Samples    : {full_stats.get('anomaly_samples',0):,}",
        "",
    ]

    if ad:
        lines += ["══ ATTACK DETECTION RATES ════════════════════════════════════"]
        for atk, rate in ad.items():
            label_ar = ATTACK_NAMES_AR.get(atk, atk)
            label_en = ATTACK_NAMES_EN.get(atk, atk)
            bar = "█" * int(rate * 20) + "░" * (20 - int(rate * 20))
            lines.append(f"  {label_ar:<25} ({label_en:<20}) {bar} {rate*100:.1f}%")
        lines.append("")

    if importance:
        lines += ["══ TOP FEATURE IMPORTANCE ═════════════════════════════════════"]
        sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
        for name, imp in sorted_imp:
            bar = "█" * int(imp * 100) + "░" * max(0, 20 - int(imp * 100))
            lines.append(f"  {name:<35} {bar} {imp*100:.2f}%")
        lines.append("")

    lines += [
        "══ RECOMMENDATIONS ═════════════════════════════════════════",
        f"  1. Accuracy: {full_stats.get('accuracy',0)*100:.1f}% — {'Excellent' if full_stats.get('accuracy',0)>.9 else 'Good'}",
        f"  2. FPR: {full_stats.get('fpr',0)*100:.2f}% — {'Excellent' if full_stats.get('fpr',0)<.05 else 'Needs tuning'}",
        f"  3. Retrain every 30 days with fresh traffic data",
        f"  4. Risk Level: {full_stats.get('risk_level', '—')}",
        "",
        "=" * 70,
        f"  SOC Anomaly Guard — {full_stats.get('report_timestamp', '—')} — {full_stats.get('report_id', '—')}",
        "  Compliant with ISO 27001, NIST SOC 2 standards",
        "=" * 70,
    ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    return output_path


# ═══════════════════════════════════════════════════════════════
# MAIN ENTRY
# ═══════════════════════════════════════════════════════════════
def generate_all_reports(model_data, output_dir):
    full = generate_full_stats(model_data)
    reports_dir = os.path.join(output_dir, 'reports')
    os.makedirs(reports_dir, exist_ok=True)

    results = {}
    results['html'] = generate_html_report(full, os.path.join(reports_dir, 'report.html'))
    results['pdf'] = generate_pdf_report(full, os.path.join(reports_dir, 'report.pdf'))
    results['csv'] = generate_csv_report(full, os.path.join(reports_dir, 'report.csv'))
    results['json'] = generate_json_report(full, os.path.join(reports_dir, 'report.json'))
    results['txt'] = generate_txt_report(full, os.path.join(reports_dir, 'report.txt'))

    print(f"Generated reports: {', '.join(k for k,v in results.items() if v)}")
    return results
