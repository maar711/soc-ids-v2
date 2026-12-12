'use strict';

const ATTACK_NAMES_AR = {
  none: 'طبيعي', tcp_syn_f: 'SYN Flood', tcp_red_w: 'دودة Red/CodeRed',
  icmp_smf: 'ICMP Smurf', udp_f: 'UDP Flood', tcp_land: 'LAND',
  tcp_w32_w: 'دودة W32/Blaster', icmp_f: 'ICMP Flood', http_f: 'HTTP Flood',
  tcp_udp_win_p: 'استغلال SMB/دودة', udp_reaper_w: 'دودة Reaper IoT',
  smtp_b: 'SMTP Brute Force', udp_0: 'UDP Port 0',
};
const SEVERITY_COLORS = { critical: '#ff1744', high: '#ff6d00', medium: '#ffd740', low: '#00e676' };
const SEVERITY_AR = { critical: 'حرج', high: 'مرتفع', medium: 'متوسط', low: 'منخفض' };

let distChart = null, donutChart = null, barChart = null, importanceChart = null, fprChart = null;
let monitorCpuMemChart = null, monitorNetChart = null, monitorAlertPie = null;
let defaultFPR = null, trainingPollId = null;
let monitorPollId = null;
const cpuHistory = [], memHistory = [], netSentHistory = [], netRecvHistory = [];
const MAX_HISTORY = 30;

document.addEventListener('DOMContentLoaded', () => {
  initTabs(); checkStatus(); bindSlider(); bindPredictForm(); bindRetrainForm(); bindFileDrop();
  bindAlertFilter();
});

function initTabs() {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`tab-panel-${target}`).classList.add('active');
      if (target === 'alerts') loadAlerts();
      if (target === 'fpr') loadFPRData();
      if (target === 'attacks') loadAttackData();
      if (target === 'training') loadModelInfo();
      if (target === 'reports') loadReportData();
      if (target === 'live') initLiveTab();
      if (target === 'monitor') startMonitor();
    });
  });
}

async function checkStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    const dot = document.getElementById('status-dot');
    const txt = document.getElementById('status-text');
    const badge = document.getElementById('model-badge');
    if (data.status === 'ready') {
      dot.className = 'status-dot online';
      txt.textContent = 'النموذج جاهز ✓';
      defaultFPR = data.default_fpr;
      document.getElementById('fpr-default').textContent = pct(data.default_fpr);
      if (badge) badge.textContent = data.model_type || 'Ensemble';
      loadMetrics(getThreshold());
      loadFeatureForm();
      updateAlertBadge(data.alert_count || 0);
    } else {
      dot.className = 'status-dot offline';
      txt.textContent = 'النموذج غير جاهز';
    }
  } catch (_) {}
}

function getThreshold() {
  const s = document.getElementById('threshold-slider');
  return s ? parseFloat(s.value) : 0.5;
}

function bindSlider() {
  const slider = document.getElementById('threshold-slider');
  if (!slider) return;
  slider.addEventListener('input', () => {
    document.getElementById('threshold-val').textContent = parseFloat(slider.value).toFixed(3);
  });
  slider.addEventListener('change', () => loadMetrics(parseFloat(slider.value)));
}

async function loadMetrics(threshold) {
  try {
    const res = await fetch('/api/metrics', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({threshold})
    });
    const d = await res.json();
    if (d.error) return;

    setStatChip('stat-accuracy', pct(d.accuracy));
    setStatChip('stat-fpr', pct(d.fpr));
    setStatChip('stat-fnr', pct(d.fnr));
    setStatChip('stat-f1', pct(d.f1_score));
    setStatChip('stat-precision', pct(d.precision));
    setStatChip('stat-recall', pct(d.recall));

    const fprChip = document.getElementById('stat-fpr');
    if (fprChip) {
      const numEl = fprChip.querySelector('.stat-num');
      if (numEl) numEl.style.color = d.fpr < 0.05 ? 'var(--green)' : (d.fpr < 0.15 ? 'var(--yellow)' : 'var(--red)');
    }

    setText('cm-tn', num(d.confusion_matrix.tn));
    setText('cm-fp', num(d.confusion_matrix.fp));
    setText('cm-fn', num(d.confusion_matrix.fn));
    setText('cm-tp', num(d.confusion_matrix.tp));

    const currentFPR = document.getElementById('fpr-current');
    if (currentFPR) currentFPR.textContent = pct(d.fpr);
    updateFPRBar(d.fpr);
    drawDistChart(d.chart_data, threshold);
  } catch (_) {}
}

function setStatChip(id, value) {
  const chip = document.getElementById(id);
  if (!chip) return;
  const numEl = chip.querySelector('.stat-num');
  if (numEl) numEl.textContent = value;
}

function updateFPRBar(fpr) {
  if (!defaultFPR || defaultFPR === 0) return;
  const bar = document.getElementById('fpr-bar');
  if (!bar) return;
  const reduction = Math.max(0, Math.min(1, 1 - (fpr / defaultFPR)));
  bar.style.width = (reduction * 100).toFixed(1) + '%';
}

function drawDistChart(chartData, threshold) {
  const canvas = document.getElementById('dist-chart');
  if (!canvas) return;
  if (distChart) distChart.destroy();
  distChart = new Chart(canvas.getContext('2d'), {
    type: 'bar',
    data: {
      labels: chartData.labels,
      datasets: [
        { label: 'تدفقات طبيعية', data: chartData.normal_counts, backgroundColor: 'rgba(0,230,118,0.4)', borderColor: '#00e676', borderWidth: 1.5 },
        { label: 'هجمات / شذوذات', data: chartData.anomaly_counts, backgroundColor: 'rgba(0,212,245,0.4)', borderColor: '#00d4f5', borderWidth: 1.5 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: {
        x: { title: {display:true, text:'درجة الاحتمالية', color:'#7a8aa0', font:{family:'Tajawal',size:12}}, ticks:{color:'#7a8aa0',font:{family:'Tajawal'}}, grid:{color:'rgba(255,255,255,0.03)'} },
        y: { title: {display:true, text:'عدد التدفقات', color:'#7a8aa0', font:{family:'Tajawal',size:12}}, ticks:{color:'#7a8aa0',font:{family:'Tajawal'}}, grid:{color:'rgba(255,255,255,0.03)'} },
      },
      plugins: { legend: {labels:{color:'#e8edf5', font:{family:'Tajawal',size:12}}}, tooltip: {mode:'index', intersect:false} },
    },
    plugins: [{
      id: 'thresholdLine',
      afterDatasetsDraw(chart) {
        const {ctx, scales:{x,y}} = chart;
        const labels = chart.data.labels;
        let closestIdx = 0, minD = Infinity;
        for (let i = 0; i < labels.length; i++) { const d = Math.abs(labels[i] - threshold); if (d < minD) { minD = d; closestIdx = i; } }
        const xPx = x.getPixelForValue(closestIdx);
        if (xPx < x.left || xPx > x.right) return;
        ctx.save(); ctx.beginPath(); ctx.strokeStyle = '#ff3d7f'; ctx.lineWidth = 2.5; ctx.setLineDash([6,4]);
        ctx.moveTo(xPx, y.top); ctx.lineTo(xPx, y.bottom); ctx.stroke();
        ctx.fillStyle = 'rgba(255,61,127,0.9)'; ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(xPx - 55, y.top + 8, 110, 22, 4); else ctx.rect(xPx - 55, y.top + 8, 110, 22);
        ctx.fill(); ctx.fillStyle = '#fff'; ctx.font = 'bold 11px Tajawal'; ctx.textAlign = 'center';
        ctx.fillText('حد القرار: ' + threshold.toFixed(2), xPx, y.top + 23); ctx.restore();
      },
    }],
  });
}

async function loadFeatureForm() {
  const container = document.getElementById('form-fields');
  if (!container) return;
  try {
    const res = await fetch('/api/features');
    const data = await res.json();
    if (!Array.isArray(data)) return;
    container.innerHTML = '';
    const shown = data.slice(0, 20);
    shown.forEach(feat => {
      const grp = document.createElement('div');
      grp.className = 'form-group';
      const lbl = document.createElement('label');
      lbl.textContent = feat.name;
      grp.appendChild(lbl);
      if (feat.type === 'categorical') {
        const sel = document.createElement('select');
        sel.className = 'form-ctrl'; sel.name = feat.name;
        feat.options.forEach(opt => { const o = document.createElement('option'); o.value = o.textContent = opt; sel.appendChild(o); });
        grp.appendChild(sel);
      } else {
        const inp = document.createElement('input');
        inp.type = 'text'; inp.className = 'form-ctrl'; inp.name = feat.name; inp.placeholder = '0'; inp.value = '0';
        grp.appendChild(inp);
      }
      container.appendChild(grp);
    });
  } catch (_) {
    if (container) container.innerHTML = '<div class="form-loading">فشل تحميل الحقول</div>';
  }
}

function bindPredictForm() {
  const form = document.getElementById('predict-form');
  if (!form) return;
  form.addEventListener('submit', async e => {
    e.preventDefault();
    const btn = document.getElementById('predict-btn');
    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> جارٍ الفحص...';
    const features = {};
    const fd = new FormData(form);
    for (const [k, v] of fd.entries()) features[k] = v;
    try {
      const res = await fetch('/api/predict', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({threshold: getThreshold(), features}),
      });
      const data = await res.json();
      showPredictResult(data);
    } catch (_) { showToast('فشل في الاتصال بالخادم'); }
    finally { btn.disabled = false; btn.innerHTML = '<i class="fa-solid fa-magnifying-glass"></i> فحص التدفق'; }
  });
}

function showPredictResult(data) {
  const box = document.getElementById('predict-result');
  if (!box) return;
  box.classList.remove('hidden', 'normal', 'anomaly');
  const sevColor = SEVERITY_COLORS[data.severity] || '#fff';
  const sevText = SEVERITY_AR[data.severity] || data.severity;
  if (data.is_anomaly || data.is_attack) {
    box.className = 'result-box anomaly';
    const atk = data.attack_type_ar || ATTACK_NAMES_AR[data.attack_type] || data.attack_type || 'هجوم';
    box.innerHTML = `<i class="fa-solid fa-triangle-exclamation" style="color:${sevColor}"></i><div><h3 style="color:${sevColor}">${atk} — شدة: ${sevText}</h3><p>درجة الهجوم: <strong style="color:${sevColor}">${data.anomaly_score ?? data.attack_score}</strong> | الثقة: ${pct(data.confidence)}</p><p>${data.recommended_action || ''}</p></div>`;
  } else {
    box.className = 'result-box normal';
    box.innerHTML = `<i class="fa-solid fa-circle-check" style="color:var(--green)"></i><div><h3 style="color:var(--green)">تدفق طبيعي ✓</h3><p>درجة الاحتمالية: <strong style="color:var(--green)">${data.anomaly_score ?? data.attack_score}</strong></p></div>`;
  }
  box.scrollIntoView({behavior:'smooth', block:'nearest'});
}

function bindAlertFilter() {
  const sel = document.getElementById('alert-severity-filter');
  if (sel) sel.addEventListener('change', () => loadAlerts(sel.value));
}

async function loadAlerts(severity = '') {
  try {
    const url = severity ? `/api/alerts?severity=${severity}` : '/api/alerts';
    const res = await fetch(url);
    const data = await res.json();
    const list = document.getElementById('alerts-list');
    if (!list) return;
    if (!data.alerts || data.alerts.length === 0) {
      list.innerHTML = '<div style="color:var(--muted);text-align:center;padding:3rem"><i class="fa-solid fa-shield-check" style="font-size:3rem;color:var(--green);display:block;margin-bottom:1rem"></i>لا توجد تنبيهات — النظام آمن</div>';
      return;
    }
    list.innerHTML = data.alerts.map(a => {
      const sevColor = SEVERITY_COLORS[a.severity] || '#fff';
      const sevText = SEVERITY_AR[a.severity] || a.severity;
      return `<div class="alert-item" style="border-right:4px solid ${sevColor}">
        <div class="alert-header"><span class="alert-severity" style="background:${sevColor}">${sevText}</span><span class="alert-time">${a.timestamp || ''}</span></div>
        <div class="alert-msg">${a.message || 'تنبيه غير محدد'}</div>
        <div class="alert-score">الدرجة: ${a.score || '—'}</div>
      </div>`;
    }).join('');
    updateAlertBadge(data.total);
    updateAlertStats(data.alerts);
  } catch (_) {}
}

function updateAlertBadge(count) {
  const badge = document.getElementById('alert-badge');
  if (badge) { badge.textContent = count; badge.style.display = count > 0 ? 'inline' : 'none'; }
}

function updateAlertStats(alerts) {
  const stats = { critical: 0, high: 0, medium: 0, low: 0 };
  alerts.forEach(a => { if (stats[a.severity] !== undefined) stats[a.severity]++; });
  setText('total-alerts', alerts.length);
  setText('critical-alerts', stats.critical);
  setText('high-alerts', stats.high);
  setText('medium-alerts', stats.medium);
}

async function clearAlerts() {
  try {
    await fetch('/api/alerts/clear', {method:'POST'});
    loadAlerts();
    showToast('تم مسح سجل التنبيهات');
  } catch (_) {}
}

async function loadFPRData() {
  try {
    const res = await fetch('/api/fpr-reduction', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({threshold: getThreshold()})
    });
    const data = await res.json();
    if (data.error) return;
    drawFPRChart(data.data);
    showFPRRecommendations(data.data);
  } catch (_) {}
}

function drawFPRChart(data) {
  const canvas = document.getElementById('fpr-chart');
  if (!canvas) return;
  if (fprChart) fprChart.destroy();
  fprChart = new Chart(canvas.getContext('2d'), {
    type: 'line',
    data: {
      labels: data.map(d => d.threshold.toFixed(2)),
      datasets: [
        { label: 'FPR (إنذار خاطئ)', data: data.map(d => d.fpr * 100), borderColor: '#ff3d7f', backgroundColor: 'rgba(255,61,127,0.1)', fill: true, tension: 0.4 },
        { label: 'Recall (اكتشاف الهجمات)', data: data.map(d => d.recall * 100), borderColor: '#00e676', backgroundColor: 'rgba(0,230,118,0.1)', fill: true, tension: 0.4 },
        { label: 'F1-Score', data: data.map(d => d.f1 * 100), borderColor: '#00d4f5', backgroundColor: 'rgba(0,212,245,0.1)', fill: true, tension: 0.4 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: {
        x: { title:{display:true,text:'عتبة القرار',color:'#7a8aa0',font:{family:'Tajawal'}}, ticks:{color:'#7a8aa0',font:{family:'Tajawal'}}, grid:{color:'rgba(255,255,255,0.03)'} },
        y: { title:{display:true,text:'النسبة %',color:'#7a8aa0',font:{family:'Tajawal'}}, ticks:{color:'#7a8aa0',font:{family:'Tajawal'}}, grid:{color:'rgba(255,255,255,0.03)'}, max:100 },
      },
      plugins: { legend:{labels:{color:'#e8edf5',font:{family:'Tajawal',size:12}}}, tooltip:{mode:'index',intersect:false} },
    },
  });
}

function showFPRRecommendations(data) {
  const box = document.getElementById('fpr-recommendations');
  if (!box) return;
  let bestF1 = 0, bestThreshold = 0.5;
  data.forEach(d => { if (d.f1 > bestF1) { bestF1 = d.f1; bestThreshold = d.threshold; } });
  let lowestFPR = 1, lowestThreshold = 0.5;
  data.forEach(d => { if (d.fpr < lowestFPR && d.recall > 0.3) { lowestFPR = d.fpr; lowestThreshold = d.threshold; } });

  box.innerHTML = `
    <div class="rec-item"><div class="rec-icon" style="color:var(--cyan)"><i class="fa-solid fa-star"></i></div><div><strong>أفضل F1-Score</strong><p>العتبة: ${bestThreshold.toFixed(2)} — F1: ${(bestF1*100).toFixed(1)}%</p></div></div>
    <div class="rec-item"><div class="rec-icon" style="color:var(--green)"><i class="fa-solid fa-shield-check"></i></div><div><strong>أقل إنذار خاطئ</strong><p>العتبة: ${lowestThreshold.toFixed(2)} — FPR: ${(lowestFPR*100).toFixed(1)}%</p></div></div>
    <div class="rec-item"><div class="rec-icon" style="color:var(--yellow)"><i class="fa-solid fa-lightbulb"></i></div><div><strong>التوصية العامة</strong><p>استخدم عتبة ${bestThreshold.toFixed(2)} للحصول على أفضل توازن بين الدقة والاسترجاع</p></div></div>
  `;
}

async function loadAttackData() {
  try {
    const [atkRes, impRes] = await Promise.all([fetch('/api/attack-stats'), fetch('/api/feature-importance')]);
    const atkData = await atkRes.json();
    const impData = await impRes.json();
    if (!atkData.error) {
      drawDonutChart(atkData.attack_type_counts);
      renderDetectionList(atkData.attack_detection_rate);
      drawAttackBarChart(atkData.attack_detection_rate);
    }
    if (!impData.error) drawImportanceChart(impData.features);
  } catch (_) {}
}

function drawDonutChart(counts) {
  const canvas = document.getElementById('attack-donut-chart');
  if (!canvas || !counts) return;
  if (donutChart) donutChart.destroy();
  const COLORS = ['#00d4f5','#ff3d7f','#00e676','#ffd740','#7c4dff','#ff6d00'];
  const labels = Object.keys(counts).map(k => ATTACK_NAMES_AR[k] || k);
  const vals = Object.values(counts);
  donutChart = new Chart(canvas.getContext('2d'), {
    type: 'doughnut',
    data: { labels, datasets: [{data: vals, backgroundColor: COLORS, borderColor: '#070b14', borderWidth: 3}] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position:'bottom', labels:{color:'#e8edf5',font:{family:'Tajawal',size:12},padding:16} } }, cutout: '65%' },
  });
}

function renderDetectionList(rates) {
  const list = document.getElementById('attack-detection-list');
  if (!list || !rates) return;
  if (Object.keys(rates).length === 0) { list.innerHTML = '<div style="color:var(--muted);text-align:center;padding:2rem">لا توجد بيانات هجمات</div>'; return; }
  list.innerHTML = Object.entries(rates).map(([atk, rate]) => {
    const pctVal = (rate * 100).toFixed(1);
    const color = rate >= 0.7 ? 'var(--green)' : (rate >= 0.4 ? 'var(--yellow)' : 'var(--red)');
    return `<div class="detection-item"><span class="detection-item-name">${ATTACK_NAMES_AR[atk] || atk}</span><div class="detection-bar-wrap"><div class="detection-bar" style="width:${pctVal}%;background:${color}"></div></div><span class="detection-pct" style="color:${color}">${pctVal}%</span></div>`;
  }).join('');
}

function drawAttackBarChart(rates) {
  const canvas = document.getElementById('attack-bar-chart');
  if (!canvas || !rates) return;
  if (barChart) barChart.destroy();
  const labels = Object.keys(rates).map(k => ATTACK_NAMES_AR[k] || k);
  const detections = Object.values(rates).map(v => +(v*100).toFixed(1));
  barChart = new Chart(canvas.getContext('2d'), {
    type: 'bar',
    data: { labels, datasets: [{ label: 'نسبة الاكتشاف %', data: detections, backgroundColor: detections.map(v => v >= 70 ? 'rgba(0,230,118,0.6)' : (v >= 40 ? 'rgba(255,215,64,0.6)' : 'rgba(255,23,68,0.6)')), borderColor: detections.map(v => v >= 70 ? '#00e676' : (v >= 40 ? '#ffd740' : '#ff1744')), borderWidth: 2, borderRadius: 6 }] },
    options: { responsive:true, maintainAspectRatio:false, indexAxis:'y', scales: { x:{max:100,ticks:{color:'#7a8aa0',font:{family:'Tajawal'},callback:v=>v+'%'},grid:{color:'rgba(255,255,255,0.03)'}}, y:{ticks:{color:'#e8edf5',font:{family:'Tajawal',size:12}},grid:{color:'rgba(255,255,255,0.03)'}} }, plugins: { legend:{display:false} } },
  });
}

function drawImportanceChart(features) {
  const canvas = document.getElementById('importance-chart');
  if (!canvas || !features) return;
  if (importanceChart) importanceChart.destroy();
  const top = features.slice(0, 15);
  importanceChart = new Chart(canvas.getContext('2d'), {
    type: 'bar',
    data: { labels: top.map(f => f.name), datasets: [{ label: 'الأهمية', data: top.map(f => f.importance * 100), backgroundColor: 'rgba(0,212,245,0.6)', borderColor: '#00d4f5', borderWidth: 2, borderRadius: 4 }] },
    options: { responsive:true, maintainAspectRatio:false, indexAxis:'y', scales: { x:{ticks:{color:'#7a8aa0',font:{family:'Tajawal'}},grid:{color:'rgba(255,255,255,0.03)'}}, y:{ticks:{color:'#e8edf5',font:{family:'Tajawal',size:10}},grid:{color:'rgba(255,255,255,0.03)'}} }, plugins: { legend:{display:false} } },
  });
}

async function loadModelInfo() {
  try {
    const res = await fetch('/api/model-stats');
    const s = await res.json();
    if (s.error) return;
    const grid = document.getElementById('model-info-grid');
    if (!grid) return;
    const items = [
      {label:'تاريخ التدريب', value: s.training_timestamp || '—'},
      {label:'عينات التدريب', value: num(s.train_size)},
      {label:'عدد الميزات', value: s.feature_count || '—'},
      {label:'إجمالي العينات', value: num(s.total_samples)},
      {label:'عينات طبيعية', value: num(s.normal_samples)},
      {label:'عينات هجمات', value: num(s.anomaly_samples)},
      {label:'عتبة القرار', value: s.threshold_used},
      {label:'الدقة (Accuracy)', value: pct(s.accuracy)},
      {label:'FPR', value: pct(s.fpr)},
      {label:'FNR', value: pct(s.fnr)},
      {label:'F1-Score', value: pct(s.f1_score)},
      {label:'Precision', value: pct(s.precision)},
      {label:'Recall', value: pct(s.recall)},
      {label:'Specificity', value: pct(s.specificity)},
    ];
    grid.innerHTML = items.map(it => `<div class="info-item"><div class="info-item-label">${it.label}</div><div class="info-item-value">${it.value}</div></div>`).join('');
  } catch (_) {}
}

async function loadReportData() {
  try {
    const res = await fetch('/api/model-stats');
    const s = await res.json();
    if (s.error) return;
    const summGrid = document.getElementById('report-summary');
    if (summGrid) {
      const rows = [
        ['الدقة', pct(s.accuracy)], ['FPR', pct(s.fpr)], ['FNR', pct(s.fnr)],
        ['F1-Score', pct(s.f1_score)], ['Precision', pct(s.precision)], ['Recall', pct(s.recall)],
        ['Specificity', pct(s.specificity)],
        ['True Negative', num(s.confusion_matrix?.tn)], ['False Positive', num(s.confusion_matrix?.fp)],
        ['False Negative', num(s.confusion_matrix?.fn)], ['True Positive', num(s.confusion_matrix?.tp)],
        ['إجمالي العينات', num(s.total_samples)], ['عتبة القرار', s.threshold_used],
      ];
      summGrid.innerHTML = rows.map(([l,v]) => `<div class="summary-row"><span class="s-label">${l}</span><span class="s-value">${v}</span></div>`).join('');
    }
  } catch (_) {}
}

async function generateAllReports() {
  const btn = document.getElementById('generate-reports-btn');
  const status = document.getElementById('reports-generation-status');
  const statusText = document.getElementById('reports-gen-text');
  if (!btn || !status) return;

  btn.disabled = true;
  btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> جارٍ التوليد...';
  status.classList.remove('hidden');

  try {
    const res = await fetch('/api/generate-reports', { method: 'POST', headers: {'Content-Type': 'application/json'} });
    const data = await res.json();
    if (data.error) {
      showToast('خطأ: ' + data.error);
      statusText.textContent = 'فشل التوليد';
    } else {
      const count = Object.keys(data.reports || {}).length;
      showToast(`تم توليد ${count} تقارير بنجاح ✓`);
      statusText.textContent = `تم التوليد بنجاح — ${count} تقارير جاهزة للتنزيل`;
    }
  } catch (e) {
    showToast('فشل الاتصال: ' + e.message);
    statusText.textContent = 'فشل الاتصال';
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<i class="fa-solid fa-file-export"></i> توليد جميع التقارير';
  }
}

async function previewReport() {
  const box = document.getElementById('report-preview-content');
  if (!box) return;
  box.classList.remove('hidden');
  box.innerHTML = '<div class="form-loading"><i class="fa-solid fa-circle-notch fa-spin"></i> جارٍ تحميل المعاينة...</div>';
  try {
    const res = await fetch('/api/report-preview');
    const data = await res.json();
    if (data.error) { box.innerHTML = '<div style="color:var(--red)">' + data.error + '</div>'; return; }
    box.innerHTML = `
      <div class="preview-section"><strong>رقم التقرير:</strong> ${data.report_id || '—'}</div>
      <div class="preview-section"><strong>التاريخ:</strong> ${data.report_timestamp || '—'}</div>
      <div class="preview-section"><strong>مستوى المخاطر:</strong> <span style="color:${data.risk_color || '#ffd740'}">${data.risk_level || '—'}</span></div>
      <div class="preview-section"><strong>الدقة:</strong> ${(data.accuracy*100).toFixed(1)}% — ${data.accuracy_grade || '—'}</div>
      <div class="preview-section"><strong>FPR:</strong> ${(data.fpr*100).toFixed(2)}% — ${data.fpr_grade || '—'}</div>
      <div class="preview-section"><strong>F1-Score:</strong> ${(data.f1_score*100).toFixed(1)}%</div>
      <div class="preview-section"><strong>نسبة الاسترجاع:</strong> ${(data.recall*100).toFixed(1)}%</div>
      <div class="preview-section"><strong>إجمالي العينات:</strong> ${(data.total_samples||0).toLocaleString('ar-SA')}</div>
      <div class="preview-section"><strong>الهجمات:</strong> ${(data.anomaly_samples||0).toLocaleString('ar-SA')} | <strong>طبيعية:</strong> ${(data.normal_samples||0).toLocaleString('ar-SA')}</div>
    `;
  } catch (e) {
    box.innerHTML = '<div style="color:var(--red)">فشل تحميل المعاينة</div>';
  }
}

async function testSOCIntegration() {
  const platform = document.getElementById('soc-test-platform').value;
  const threshold = parseFloat(document.getElementById('soc-test-threshold').value);
  const resultBox = document.getElementById('soc-test-result');
  const sampleEvent = { src_ip: '192.168.1.100', dst_ip: '10.0.0.1', protocol: 'TCP', src_port: '443', dst_port: '80' };

  const endpoints = {
    siem: '/api/soc-integration/siem', splunk: '/api/soc-integration/splunk',
    qradar: '/api/soc-integration/qradar', sentinel: '/api/soc-integration/sentinel',
    chronicle: '/api/soc-integration/chronicle', elastic: '/api/soc-integration/elastic',
    soar: '/api/soc-integration/soar', xsoar: '/api/soc-integration/xsoar',
    swimlane: '/api/soc-integration/swimlane', xdr: '/api/soc-integration/xdr',
    crowdstrike: '/api/soc-integration/crowdstrike', defender: '/api/soc-integration/defender',
    sentinelone: '/api/soc-integration/sentinelone',
  };

  const payloads = {
    elastic: { hits: [{_source: sampleEvent}], threshold },
    crowdstrike: { detections: [{behaviors: [sampleEvent]}], threshold },
    defender: { alerts: [{evidence: [sampleEvent]}], threshold },
    sentinelone: { alerts: [{data: sampleEvent}], threshold },
    xsoar: { incidents: [{CustomFields: sampleEvent}], threshold },
    swimlane: { cases: [{data: sampleEvent}], threshold },
    qradar: { events: [{payload: sampleEvent}], threshold },
  };

  const payload = payloads[platform] || { events: [sampleEvent], threshold };

  try {
    resultBox.textContent = 'جارٍ الاختبار...';
    const res = await fetch(endpoints[platform], { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload) });
    const data = await res.json();
    resultBox.textContent = JSON.stringify(data, null, 2);
    showToast('تم اختبار الربط بنجاح ✓');
  } catch (e) { resultBox.textContent = 'خطأ في الاتصال: ' + e.message; }
}

function testPlatform(platformId) {
  const select = document.getElementById('soc-test-platform');
  if (select) {
    select.value = platformId;
    testSOCIntegration();
  }
}

function showCodeTab(tab) {
  document.querySelectorAll('.code-tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.code-block').forEach(b => b.classList.add('hidden'));
  event.target.classList.add('active');
  const el = document.getElementById('code-' + tab);
  if (el) el.classList.remove('hidden');
}

function bindRetrainForm() {
  const form = document.getElementById('retrain-form');
  if (!form) return;
  form.addEventListener('submit', async e => {
    e.preventDefault();
    const btn = document.getElementById('retrain-btn');
    const progress = document.getElementById('training-progress');
    const progText = document.getElementById('training-progress-text');
    const progBar = document.getElementById('prog-bar-anim');
    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> جارٍ الإرسال...';
    progress.classList.remove('hidden');
    if (progBar) progBar.style.animationPlayState = 'running';
    const fd = new FormData(form);
    fd.set('shuffle', document.getElementById('shuffle-toggle')?.checked ? 'true' : 'false');
    try {
      const res = await fetch('/api/retrain', {method:'POST', body: fd});
      const data = await res.json();
      if (data.error) { showToast('خطأ: ' + data.error); progress.classList.add('hidden'); }
      else { showToast('بدأ التدريب في الخلفية'); pollTrainingStatus(progText, progress, btn, progBar); }
    } catch (_) { showToast('فشل الاتصال بالخادم'); progress.classList.add('hidden'); }
    finally { btn.disabled = false; btn.innerHTML = '<i class="fa-solid fa-play"></i> بدء إعادة التدريب'; }
  });
}

function pollTrainingStatus(progText, progress, btn, progBar) {
  if (trainingPollId) clearInterval(trainingPollId);
  trainingPollId = setInterval(async () => {
    try {
      const res = await fetch('/api/training-status');
      const data = await res.json();
      if (progText) progText.textContent = data.progress || 'جارٍ التدريب...';
      if (!data.running) {
        clearInterval(trainingPollId);
        if (progBar) progBar.style.animationPlayState = 'paused';
        if (data.error) { showToast('فشل التدريب: ' + data.error); if (progText) progText.textContent = 'فشل التدريب ⚠'; }
        else { showToast('اكتمل التدريب بنجاح ✓'); if (progText) progText.textContent = 'اكتمل التدريب ✓'; setTimeout(() => { progress.classList.add('hidden'); checkStatus(); }, 2000); }
      }
    } catch (_) {}
  }, 2000);
}

function bindFileDrop() {
  const zone = document.getElementById('file-drop-zone');
  const input = document.getElementById('csv-file-input');
  const disp = document.getElementById('file-name-display');
  if (!zone || !input) return;
  zone.addEventListener('click', () => input.click());
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => { e.preventDefault(); zone.classList.remove('drag-over'); const file = e.dataTransfer.files[0]; if (file) { input.files = e.dataTransfer.files; if (disp) disp.textContent = file.name; } });
  input.addEventListener('change', () => { if (input.files[0] && disp) disp.textContent = input.files[0].name; });
}

function copyEndpoint(path) {
  const full = window.location.origin + path;
  navigator.clipboard.writeText(full).then(() => showToast('تم نسخ: ' + full));
}

function pct(v) { return v !== undefined && v !== null ? (v * 100).toFixed(2) + '%' : '—'; }
function num(v) { return v !== undefined && v !== null ? Number(v).toLocaleString('ar-SA') : '—'; }
function setText(id, val) { const el = document.getElementById(id); if (el) el.textContent = val; }
function showToast(msg, duration = 3000) { const toast = document.getElementById('toast'); if (!toast) return; toast.textContent = msg; toast.classList.remove('hidden'); setTimeout(() => toast.classList.add('hidden'), duration); }

// ═══ LIVE CAPTURE ═══
let livePollId = null;

function initLiveTab() {
  loadLiveInterfaces();
}

async function loadLiveInterfaces() {
  try {
    const res = await fetch('/api/live/interfaces');
    const data = await res.json();
    const sel = document.getElementById('live-interface');
    if (!sel) return;
    sel.innerHTML = '<option value="">— اختر الواجهة —</option>';
    (data.interfaces || []).forEach(iface => {
      const opt = document.createElement('option');
      opt.value = iface.name;
      opt.textContent = iface.name + (iface.ip ? ` (${iface.ip})` : '');
      sel.appendChild(opt);
    });
  } catch (_) {}
}

async function startLiveCapture() {
  const iface = document.getElementById('live-interface')?.value || null;
  const threshold = parseFloat(document.getElementById('live-threshold')?.value || 0.5);
  const startBtn = document.getElementById('live-start-btn');
  const stopBtn = document.getElementById('live-stop-btn');

  if (startBtn) { startBtn.disabled = true; startBtn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> جارٍ البدء...'; }

  try {
    const res = await fetch('/api/live/start', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ interface: iface, threshold })
    });
    const data = await res.json();
    if (data.error) {
      showToast('خطأ: ' + data.error);
      if (startBtn) { startBtn.disabled = false; startBtn.innerHTML = '<i class="fa-solid fa-play"></i> بدء التقاط'; }
      return;
    }
    showToast('بدأ التقاط الحركة ✓');
    if (startBtn) startBtn.disabled = true;
    if (stopBtn) stopBtn.disabled = false;
    setText('live-status-dot', 'تسجيل...');
    document.getElementById('live-status-dot').style.color = 'var(--green)';
    startLivePolling();
  } catch (e) {
    showToast('فشل الاتصال: ' + e.message);
    if (startBtn) { startBtn.disabled = false; startBtn.innerHTML = '<i class="fa-solid fa-play"></i> بدء التقاط'; }
  }
}

async function stopLiveCapture() {
  try {
    const res = await fetch('/api/live/stop', { method: 'POST' });
    const data = await res.json();
    showToast('تم إيقاف التقاط الحركة');
    stopLivePolling();
    setText('live-status-dot', 'متوقف');
    document.getElementById('live-status-dot').style.color = 'var(--muted)';
    document.getElementById('live-start-btn').disabled = false;
    document.getElementById('live-stop-btn').disabled = true;
    if (data.stats) updateLiveStats(data.stats);
  } catch (e) {
    showToast('فشل الإيقاف: ' + e.message);
  }
}

function startLivePolling() {
  if (livePollId) clearInterval(livePollId);
  livePollId = setInterval(async () => {
    try {
      const res = await fetch('/api/live/results?limit=50');
      const data = await res.json();
      if (data.stats) updateLiveStats(data.stats);
      if (data.results) renderLiveResults(data.results);
      if (data.stats && !data.stats.capturing) {
        stopLivePolling();
        setText('live-status-dot', 'متوقف');
        document.getElementById('live-status-dot').style.color = 'var(--muted)';
        document.getElementById('live-start-btn').disabled = false;
        document.getElementById('live-stop-btn').disabled = true;
      }
    } catch (_) {}
  }, 2000);
}

function stopLivePolling() {
  if (livePollId) { clearInterval(livePollId); livePollId = null; }
}

function updateLiveStats(stats) {
  setText('live-elapsed', stats.elapsed_seconds ? stats.elapsed_seconds.toFixed(0) + 's' : '0s');
  setText('live-packets', num(stats.total_packets));
  setText('live-flows', num(stats.total_flows));
  setText('live-pps', stats.packets_per_second ? stats.packets_per_second.toFixed(1) : '0');
  setText('live-anomalies', num(stats.anomalies_detected));
  const anomEl = document.getElementById('live-anomalies');
  if (anomEl && stats.anomalies_detected > 0) anomEl.style.color = 'var(--red)';
}

function renderLiveResults(results) {
  const container = document.getElementById('live-results-list');
  if (!container) return;
  if (!results || results.length === 0) {
    container.innerHTML = '<div style="color:var(--muted);text-align:center;padding:2rem"><i class="fa-solid fa-clock" style="font-size:1.5rem;display:block;margin-bottom:.5rem"></i>جارٍ الانتظار...</div>';
    return;
  }
  const rows = results.slice().reverse().map(r => {
    const isAnomaly = r.is_anomaly;
    const sevColor = SEVERITY_COLORS[r.severity] || '#fff';
    const sevText = SEVERITY_AR[r.severity] || r.severity;
    const rowBg = isAnomaly ? 'rgba(255,23,68,.08)' : 'rgba(0,0,0,.1)';
    return `<div class="live-result-item" style="background:${rowBg};border-right:4px solid ${isAnomaly ? sevColor : 'var(--border)'}">
      <div class="live-result-main">
        <span class="live-proto">${r.protocol || '—'}</span>
        <span class="live-ip">${r.src_ip || '—'}</span>
        <i class="fa-solid fa-arrow-left" style="color:var(--muted);font-size:.7rem"></i>
        <span class="live-ip">${r.dst_ip || '—'}</span>
        <span class="live-port">:${r.dst_port || '—'}</span>
      </div>
      <div class="live-result-meta">
        <span class="live-score" style="color:${isAnomaly ? sevColor : 'var(--green)'}">${r.anomaly_score?.toFixed(3) || '—'}</span>
        ${isAnomaly ? `<span class="live-severity" style="background:${sevColor}">${r.attack_type_ar || sevText}</span>` : '<span class="live-normal">طبيعي</span>'}
        <span class="live-time">${r.timestamp || '—'}</span>
      </div>
    </div>`;
  });
  container.innerHTML = rows.join('');
}

// ═══ MONITOR DASHBOARD ═══
function startMonitor() {
  if (monitorPollId) clearInterval(monitorPollId);
  loadMonitorData();
  monitorPollId = setInterval(loadMonitorData, 2000);
}

function stopMonitor() {
  if (monitorPollId) { clearInterval(monitorPollId); monitorPollId = null; }
}

async function loadMonitorData() {
  try {
    const res = await fetch('/api/dashboard-live');
    const data = await res.json();
    if (data.error) return;
    updateMonitorGauges(data.system);
    updateMonitorCharts(data.system, data.timestamp);
    updateMonitorAlerts(data.alerts);
    updateMonitorModel(data.model);
    updateMonitorNetLive(data.system, data.live);
  } catch (_) {}
}

function updateMonitorGauges(sys) {
  if (!sys) return;
  const cpu = sys.cpu_percent || 0;
  const mem = sys.memory_percent || 0;
  const netVal = Math.min(100, ((sys.net_sent_gb + sys.net_recv_gb) * 10) % 100);
  setGauge('gauge-cpu-ring', cpu, 'cpu-fill');
  setGauge('gauge-mem-ring', mem, 'mem-fill');
  setGauge('gauge-net-ring', netVal, 'net-fill');
  setText('gauge-cpu-val', cpu.toFixed(1) + '%');
  setText('gauge-mem-val', mem.toFixed(1) + '%');
  setText('gauge-net-val', (sys.net_recv_gb || 0).toFixed(1) + ' GB');
}

function setGauge(id, percent, fillClass) {
  const el = document.getElementById(id);
  if (!el) return;
  const circumference = 2 * Math.PI * 52;
  const offset = circumference - (percent / 100) * circumference;
  el.style.strokeDasharray = circumference;
  el.style.strokeDashoffset = offset;
}

function updateMonitorCharts(sys, timestamp) {
  if (!sys) return;
  cpuHistory.push({ t: timestamp, v: sys.cpu_percent });
  memHistory.push({ t: timestamp, v: sys.memory_percent });
  netSentHistory.push({ t: timestamp, v: sys.net_sent_gb });
  netRecvHistory.push({ t: timestamp, v: sys.net_recv_gb });
  if (cpuHistory.length > MAX_HISTORY) cpuHistory.shift();
  if (memHistory.length > MAX_HISTORY) memHistory.shift();
  if (netSentHistory.length > MAX_HISTORY) netSentHistory.shift();
  if (netRecvHistory.length > MAX_HISTORY) netRecvHistory.shift();
  drawMonitorCpuMem();
  drawMonitorNet();
}

function drawMonitorCpuMem() {
  const canvas = document.getElementById('monitor-cpu-mem-chart');
  if (!canvas) return;
  if (monitorCpuMemChart) monitorCpuMemChart.destroy();
  monitorCpuMemChart = new Chart(canvas.getContext('2d'), {
    type: 'line',
    data: {
      labels: cpuHistory.map(h => h.t),
      datasets: [
        { label: 'المعالج %', data: cpuHistory.map(h => h.v), borderColor: '#00d4f5', backgroundColor: 'rgba(0,212,245,0.1)', fill: true, tension: 0.4, pointRadius: 2 },
        { label: 'الذاكرة %', data: memHistory.map(h => h.v), borderColor: '#ff3d7f', backgroundColor: 'rgba(255,61,127,0.1)', fill: true, tension: 0.4, pointRadius: 2 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false, animation: { duration: 500 },
      scales: {
        x: { ticks: { color: '#7a8aa0', font: { family: 'Tajawal', size: 10 }, maxTicksLimit: 8 }, grid: { color: 'rgba(255,255,255,0.03)' } },
        y: { min: 0, max: 100, ticks: { color: '#7a8aa0', font: { family: 'Tajawal' }, callback: v => v + '%' }, grid: { color: 'rgba(255,255,255,0.03)' } },
      },
      plugins: { legend: { labels: { color: '#e8edf5', font: { family: 'Tajawal', size: 11 } } } },
    },
  });
}

function drawMonitorNet() {
  const canvas = document.getElementById('monitor-net-chart');
  if (!canvas) return;
  if (monitorNetChart) monitorNetChart.destroy();
  monitorNetChart = new Chart(canvas.getContext('2d'), {
    type: 'line',
    data: {
      labels: netSentHistory.map(h => h.t),
      datasets: [
        { label: 'مرسل GB', data: netSentHistory.map(h => h.v), borderColor: '#00e676', backgroundColor: 'rgba(0,230,118,0.1)', fill: true, tension: 0.4, pointRadius: 2 },
        { label: 'مستلم GB', data: netRecvHistory.map(h => h.v), borderColor: '#ffd740', backgroundColor: 'rgba(255,215,64,0.1)', fill: true, tension: 0.4, pointRadius: 2 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false, animation: { duration: 500 },
      scales: {
        x: { ticks: { color: '#7a8aa0', font: { family: 'Tajawal', size: 10 }, maxTicksLimit: 8 }, grid: { color: 'rgba(255,255,255,0.03)' } },
        y: { ticks: { color: '#7a8aa0', font: { family: 'Tajawal' }, callback: v => v + ' GB' }, grid: { color: 'rgba(255,255,255,0.03)' } },
      },
      plugins: { legend: { labels: { color: '#e8edf5', font: { family: 'Tajawal', size: 11 } } } },
    },
  });
}

function updateMonitorAlerts(alerts) {
  if (!alerts) return;
  setText('m-alert-crit', alerts.counts?.critical || 0);
  setText('m-alert-high', alerts.counts?.high || 0);
  setText('m-alert-med', alerts.counts?.medium || 0);
  setText('m-alert-low', alerts.counts?.low || 0);
  const feed = document.getElementById('monitor-alerts-feed');
  if (!feed) return;
  const recent = alerts.recent || [];
  if (recent.length === 0) {
    feed.innerHTML = '<div class="monitor-empty"><i class="fa-solid fa-shield-check"></i> لا توجد تنبيهات — النظام آمن</div>';
    drawMonitorAlertPie(alerts.counts);
    return;
  }
  feed.innerHTML = recent.map(a => {
    const sevColor = SEVERITY_COLORS[a.severity] || '#fff';
    const sevText = SEVERITY_AR[a.severity] || a.severity;
    return `<div class="monitor-alert-item" style="border-right:3px solid ${sevColor}">
      <span class="monitor-alert-sev" style="background:${sevColor}">${sevText}</span>
      <span class="monitor-alert-msg">${a.message || '—'}</span>
      <span class="monitor-alert-time">${a.timestamp || ''}</span>
    </div>`;
  }).join('');
  drawMonitorAlertPie(alerts.counts);
}

function drawMonitorAlertPie(counts) {
  const canvas = document.getElementById('monitor-alert-pie');
  if (!canvas || !counts) return;
  if (monitorAlertPie) monitorAlertPie.destroy();
  const values = [counts.critical || 0, counts.high || 0, counts.medium || 0, counts.low || 0];
  const total = values.reduce((a, b) => a + b, 0);
  if (total === 0) return;
  monitorAlertPie = new Chart(canvas.getContext('2d'), {
    type: 'doughnut',
    data: {
      labels: ['حرج', 'مرتفع', 'متوسط', 'منخفض'],
      datasets: [{ data: values, backgroundColor: ['#ff1744', '#ff6d00', '#ffd740', '#00e676'], borderColor: '#070b14', borderWidth: 3 }],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { color: '#e8edf5', font: { family: 'Tajawal', size: 11 } } } }, cutout: '60%' },
  });
}

function updateMonitorModel(model) {
  const container = document.getElementById('monitor-model-info');
  if (!container || !model) return;
  const items = [
    { label: 'النموذج', value: model.model_type || '—', color: 'var(--cyan)' },
    { label: 'الدقة', value: pct(model.accuracy), color: 'var(--green)' },
    { label: 'FPR', value: pct(model.fpr), color: 'var(--pink)' },
    { label: 'F1-Score', value: pct(model.f1_score), color: 'var(--yellow)' },
  ];
  container.innerHTML = items.map(it => `<div class="monitor-model-item">
    <span class="mm-label">${it.label}</span>
    <span class="mm-val" style="color:${it.color}">${it.value}</span>
  </div>`).join('');
}

function updateMonitorNetLive(sys, live) {
  if (!sys) return;
  setText('m-net-sent', num(sys.net_sent_gb ? Math.round(sys.net_sent_gb * 1024) : 0) + ' MB');
  setText('m-net-recv', num(sys.net_recv_gb ? Math.round(sys.net_recv_gb * 1024) : 0) + ' MB');
  setText('m-net-sent-gb', (sys.net_sent_gb || 0).toFixed(2) + ' GB');
  setText('m-net-recv-gb', (sys.net_recv_gb || 0).toFixed(2) + ' GB');
  const ifList = document.getElementById('monitor-interfaces');
  if (ifList && live && live.interface) {
    ifList.innerHTML = `<div class="monitor-active-iface"><i class="fa-solid fa-circle" style="color:var(--green);font-size:.6rem"></i> واجهة نشطة: <strong>${live.interface}</strong> — الحزم: ${live.total_packets || 0} — الشذوذات: <live.anomalies_detected || 0}</div>`;
  }
}
