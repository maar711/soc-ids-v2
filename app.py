"""
SOC Anomaly Guard — Full Arabic Interactive Platform
Features: RF+IF Ensemble, FPR Reduction, Alert Filtering, SOC Integration
"""
import os
import csv
import json
import threading
import time
import uuid
import numpy as np
import joblib
import features as featlib
from flask import Flask, render_template, request, jsonify, send_file

app = Flask(__name__)

base_dir = os.path.dirname(os.path.abspath(__file__))
ensemble_model_path = os.path.join(base_dir, 'soc_model_ensemble.joblib')
legacy_model_path = os.path.join(base_dir, 'isolation_forest_model.joblib')

model_data = None
training_status = {'running': False, 'progress': '', 'error': None}

alert_history = []
alert_history_lock = threading.Lock()
ALERT_HISTORY_MAX = 500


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


def load_model_if_exists():
    global model_data
    if model_data is not None:
        return model_data
    for path in [ensemble_model_path, legacy_model_path]:
        if os.path.exists(path):
            try:
                model_data = joblib.load(path)
                return model_data
            except Exception as e:
                print(f"Error loading model: {e}")
    return None


def confusion_matrix_custom(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return tn, fp, fn, tp


def add_alert(alert):
    with alert_history_lock:
        alert['id'] = str(uuid.uuid4())[:8]
        alert['timestamp'] = time.strftime('%Y-%m-%d %H:%M:%S')
        alert_history.insert(0, alert)
        if len(alert_history) > ALERT_HISTORY_MAX:
            alert_history.pop()


# ═══════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════
@app.route('/')
def index():
    load_model_if_exists()
    return render_template('index.html', trained=(model_data is not None))


@app.route('/api/status')
def get_status():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'status': 'not_ready', 'message': 'Model not available'})
    s = model_data.get('stats', {})
    return jsonify({
        'status': 'ready',
        'model_type': model_data.get('model_type', 'unknown'),
        'default_fpr': s.get('fpr', model_data.get('default_fpr', 0)),
        'default_accuracy': s.get('accuracy', model_data.get('default_accuracy', 0)),
        'pr_auc': model_data.get('pr_auc', s.get('pr_auc', 0)),
        'threshold': model_data.get('threshold', 0.5),
        'class_names': model_data.get('class_names', []),
        'features': model_data.get('feature_names', []),
        'training_timestamp': s.get('training_timestamp', '-'),
        'feature_count': s.get('feature_count', len(model_data.get('feature_names', []))),
        'train_size': model_data.get('training_meta', {}).get('rows', 0),
        'alert_count': len(alert_history),
    })


@app.route('/api/model-stats')
def model_stats():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    return jsonify(model_data.get('stats', {}))


@app.route('/api/metrics', methods=['POST'])
def get_metrics():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    test_scores = np.array(model_data['test_scores'])
    test_labels = np.array(model_data['test_labels'])
    y_pred = np.where(test_scores >= threshold, 1, 0)
    tn, fp, fn, tp = confusion_matrix_custom(test_labels, y_pred)
    total = len(test_labels)
    accuracy = round((tn + tp) / total, 4) if total > 0 else 0
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0
    fnr = round(fn / (fn + tp), 4) if (fn + tp) > 0 else 0
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0
    specificity = round(tn / (tn + fp), 4) if (tn + fp) > 0 else 0
    bins = np.linspace(0, 1, 35)
    normal_hist, _ = np.histogram(test_scores[test_labels == 0], bins=bins)
    anomaly_hist, _ = np.histogram(test_scores[test_labels == 1], bins=bins)
    bin_centers = (0.5 * (bins[:-1] + bins[1:])).tolist()
    return jsonify({
        'accuracy': accuracy, 'fpr': fpr, 'fnr': fnr, 'f1_score': f1,
        'precision': precision, 'recall': recall, 'specificity': specificity,
        'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp},
        'chart_data': {'labels': [round(x, 3) for x in bin_centers],
                       'normal_counts': normal_hist.tolist(),
                       'anomaly_counts': anomaly_hist.tolist()},
    })


@app.route('/api/attack-stats')
def attack_stats():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    s = model_data.get('stats', {})
    return jsonify({
        'attack_type_counts': s.get('attack_type_counts', {}),
        'attack_detection_rate': s.get('attack_detection_rate', {}),
    })


@app.route('/api/feature-importance')
def feature_importance():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    importance = model_data.get('feature_importance', {})
    sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:20]
    return jsonify({'features': [{'name': k, 'importance': v} for k, v in sorted_imp]})


@app.route('/api/alerts')
def get_alerts():
    severity_filter = request.args.get('severity', '')
    with alert_history_lock:
        alerts = alert_history.copy()
    if severity_filter:
        alerts = [a for a in alerts if a.get('severity') == severity_filter]
    return jsonify({'alerts': alerts, 'total': len(alerts)})


@app.route('/api/alerts/clear', methods=['POST'])
def clear_alerts():
    global alert_history
    with alert_history_lock:
        alert_history = []
    return jsonify({'message': 'Alerts cleared'})


@app.route('/api/features')
def get_features():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    importance = featlib.raw_feature_importance(model_data.get('feature_importance', {}))
    result = []
    for name in featlib.RAW_INPUT_NAMES:
        schema = dict(featlib.RAW_INPUT_SCHEMA.get(name, {}))
        schema['name'] = name
        schema['importance'] = importance.get(name, 0)
        result.append(schema)
    result.sort(key=lambda x: x.get('importance', 0), reverse=True)
    return jsonify(result)


@app.route('/api/predict', methods=['POST'])
def predict():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    raw_features = data.get('features', {})
    try:
        result = featlib.predict_bundle(model_data, [raw_features], threshold)[0]
    except Exception as exc:
        return jsonify({'error': str(exc)}), 400
    result['anomaly_score'] = result['attack_score']
    result['is_anomaly'] = result['is_attack']
    result['prediction'] = 'Attack' if result['is_attack'] else 'Normal'
    if result['is_attack']:
        add_alert({
            'type': 'prediction',
            'severity': result['severity'],
            'score': result['attack_score'],
            'message': f"{result['attack_type_ar']} detected ({result['attack_score']:.4f})",
        })
    return jsonify(result)


@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    rows = data.get('rows', [])
    min_severity = data.get('min_severity', 'low')
    if not rows:
        return jsonify({'results': [], 'total': 0, 'attacks': 0, 'normal': 0})
    predictions = featlib.predict_bundle(model_data, rows, threshold)
    severity_order = {'critical': 3, 'high': 2, 'medium': 1, 'low': 0}
    min_sev = severity_order.get(min_severity, 0)
    results = []
    for i, pred in enumerate(predictions):
        entry = {'index': i, 'anomaly_score': pred['attack_score'],
                 'is_anomaly': pred['is_attack'], 'severity': pred['severity'],
                 'attack_type': pred['attack_type'], 'attack_type_ar': pred['attack_type_ar'],
                 'recommended_action': pred['recommended_action'],
                 'label': 'Attack' if pred['is_attack'] else 'Normal'}
        if severity_order.get(entry['severity'], 0) >= min_sev:
            results.append(entry)
    total = len(predictions)
    n_attack = sum(1 for p in predictions if p['is_attack'])
    return jsonify({
        'results': results, 'total': total, 'attacks_detected': n_attack,
        'normal_detected': total - n_attack,
        'attack_ratio': round(n_attack / total, 4) if total > 0 else 0,
        'filtered_count': len(results),
    })


@app.route('/api/download-report/<fmt>')
def download_report(fmt):
    fmt = fmt.lower()
    allowed = {'txt', 'json', 'csv', 'html', 'pdf'}
    if fmt not in allowed:
        return jsonify({'error': 'Unsupported format'}), 400
    report_file = os.path.join(base_dir, 'reports', f'report.{fmt}')
    if not os.path.exists(report_file):
        load_model_if_exists()
        if model_data is None:
            return jsonify({'error': 'Model not available'}), 400
        try:
            import report_generator as rg
            rg.generate_all_reports(model_data, base_dir)
        except Exception as e:
            return jsonify({'error': f'Report generation failed: {e}'}), 500
    if not os.path.exists(report_file):
        return jsonify({'error': 'Report file not found'}), 404
    mime_map = {'txt': 'text/plain', 'json': 'application/json', 'csv': 'text/csv',
                'html': 'text/html', 'pdf': 'application/pdf'}
    return send_file(report_file, mimetype=mime_map[fmt],
                     as_attachment=True, download_name=f'SOC_Report.{fmt}')


@app.route('/api/generate-reports', methods=['POST'])
def api_generate_reports():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    try:
        import report_generator as rg
        results = rg.generate_all_reports(model_data, base_dir)
        return jsonify({'message': 'Reports generated', 'reports': {k: v for k, v in results.items() if v}})
    except Exception as e:
        return jsonify({'error': f'Failed: {e}'}), 500


@app.route('/api/report-preview')
def report_preview():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    try:
        import report_generator as rg
        return jsonify(rg.generate_full_stats(model_data))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/retrain', methods=['POST'])
def retrain():
    global model_data, training_status
    if training_status['running']:
        return jsonify({'error': 'Training already running'}), 409
    shuffle = request.form.get('shuffle', 'true').lower() == 'true'
    csv_src = request.form.get('csv_path', '')
    threshold = float(request.form.get('threshold', 0.5))
    train_size = int(request.form.get('train_size', 300000))
    uploaded_file = request.files.get('file')
    if uploaded_file:
        temp_path = os.path.join(base_dir, '_uploaded_data.csv')
        uploaded_file.save(temp_path)
        csv_src = temp_path
    elif not csv_src:
        csv_src = os.path.join(base_dir, 'allFlows.csv')
    if not os.path.exists(csv_src):
        return jsonify({'error': f'File not found: {csv_src}'}), 400
    def _run():
        global model_data, training_status
        training_status = {'running': True, 'progress': 'Reading data...', 'error': None}
        try:
            import train_v2 as tf
            training_status['progress'] = 'Training LightGBM models...'
            new_data, stats = tf.train_improved(csv_src, base_dir, train_size=train_size,
                                                shuffle=shuffle, threshold=threshold)
            model_data = new_data
            training_status['progress'] = 'Training completed'
        except Exception as e:
            training_status['error'] = str(e)
            training_status['progress'] = f'Training failed: {e}'
        finally:
            training_status['running'] = False
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return jsonify({'message': 'Training started'})


@app.route('/api/training-status')
def get_training_status():
    return jsonify(training_status)


@app.route('/api/fpr-reduction', methods=['POST'])
def fpr_reduction():
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    test_scores = np.array(model_data['test_scores'])
    test_labels = np.array(model_data['test_labels'])
    thresholds = np.arange(0.01, 0.991, 0.04)
    reduction_data = []
    for t in thresholds:
        y_pred = np.where(test_scores >= t, 1, 0)
        tn, fp, fn, tp = confusion_matrix_custom(test_labels, y_pred)
        total = len(test_labels)
        fpr_val = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0
        recall_val = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0
        prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0
        f1_val = round(2 * prec * recall_val / (prec + recall_val), 4) if (prec + recall_val) > 0 else 0
        reduction_data.append({'threshold': round(float(t), 3), 'fpr': fpr_val,
                               'recall': recall_val, 'f1': f1_val})
    return jsonify({'data': reduction_data, 'recommended_threshold': model_data.get('threshold', 0.5)})


# ═══════════════════════════════════════════════════════════════
# SOC INTEGRATIONS
# ═══════════════════════════════════════════════════════════════
@app.route('/api/soc-integration/siem', methods=['POST'])
def soc_siem():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_siem(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/splunk', methods=['POST'])
def soc_splunk():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_splunk(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/qradar', methods=['POST'])
def soc_qradar():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_qradar(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/sentinel', methods=['POST'])
def soc_sentinel():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_sentinel(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/chronicle', methods=['POST'])
def soc_chronicle():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_chronicle(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/elastic', methods=['POST'])
def soc_elastic():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    hits = data.get('hits', [])
    if not hits: return jsonify({'error': 'No data'}), 400
    results = []
    for hit in hits:
        source = hit.get('_source', hit)
        pred = soc._predict_event(model_data, source, threshold)
        results.append({'id': hit.get('_id', ''), 'anomaly_score': pred['anomaly_score'],
                        'is_anomaly': pred['is_anomaly'], 'risk_level': pred['severity']})
    return jsonify({'results': results, 'total': len(results)})

@app.route('/api/soc-integration/soar', methods=['POST'])
def soc_soar():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_soar(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/xsoar', methods=['POST'])
def soc_xsoar():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_xsoar(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/swimlane', methods=['POST'])
def soc_swimlane():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_swimlane(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/xdr', methods=['POST'])
def soc_xdr():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_xdr(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/crowdstrike', methods=['POST'])
def soc_crowdstrike():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_crowdstrike(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/defender', methods=['POST'])
def soc_defender():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_defender(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)

@app.route('/api/soc-integration/sentinelone', methods=['POST'])
def soc_sentinelone():
    load_model_if_exists()
    if model_data is None: return jsonify({'error': 'Model not loaded'}), 400
    import soc_integrations as soc
    data = request.get_json() or {}
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    result, code = soc.process_sentinelone(model_data, data, threshold)
    if isinstance(result, dict) and 'error' in result: return jsonify(result), code
    return jsonify(result)


@app.route('/api/soc-platforms')
def list_soc_platforms():
    return jsonify({
        'siem': [
            {'id': 'splunk', 'name': 'Splunk ES', 'endpoint': '/api/soc-integration/splunk'},
            {'id': 'qradar', 'name': 'IBM QRadar', 'endpoint': '/api/soc-integration/qradar'},
            {'id': 'sentinel', 'name': 'Microsoft Sentinel', 'endpoint': '/api/soc-integration/sentinel'},
            {'id': 'chronicle', 'name': 'Google Chronicle', 'endpoint': '/api/soc-integration/chronicle'},
            {'id': 'elastic', 'name': 'Elastic Security', 'endpoint': '/api/soc-integration/elastic'},
        ],
        'soar': [
            {'id': 'xsoar', 'name': 'Cortex XSOAR', 'endpoint': '/api/soc-integration/xsoar'},
            {'id': 'soar', 'name': 'Splunk SOAR', 'endpoint': '/api/soc-integration/soar'},
            {'id': 'swimlane', 'name': 'Swimlane', 'endpoint': '/api/soc-integration/swimlane'},
        ],
        'xdr': [
            {'id': 'crowdstrike', 'name': 'CrowdStrike Falcon', 'endpoint': '/api/soc-integration/crowdstrike'},
            {'id': 'defender', 'name': 'Microsoft Defender XDR', 'endpoint': '/api/soc-integration/defender'},
            {'id': 'sentinelone', 'name': 'SentinelOne', 'endpoint': '/api/soc-integration/sentinelone'},
        ],
    })


# ═══════════════════════════════════════════════════════════════
# LIVE NETWORK CAPTURE
# ═══════════════════════════════════════════════════════════════
live_capture_instance = None

def get_live_capture():
    global live_capture_instance
    load_model_if_exists()
    if model_data is None:
        return None
    if live_capture_instance is None:
        import live_capture as lc
        live_capture_instance = lc.LiveCapture(model_data)
    return live_capture_instance


@app.route('/api/live/interfaces')
def live_interfaces():
    try:
        import live_capture as lc
        cap = get_live_capture()
        if cap is None:
            return jsonify({'error': 'Model not loaded'}), 400
        return jsonify({'interfaces': cap.get_interfaces()})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/live/start', methods=['POST'])
def live_start():
    global live_capture_instance
    load_model_if_exists()
    if model_data is None:
        return jsonify({'error': 'Model not loaded'}), 400
    import live_capture as lc
    data = request.get_json() or {}
    interface = data.get('interface', None)
    threshold = float(data.get('threshold', model_data.get('threshold', 0.5)))
    live_capture_instance = lc.LiveCapture(model_data, threshold)
    result = live_capture_instance.start(interface)
    return jsonify(result)


@app.route('/api/live/stop', methods=['POST'])
def live_stop():
    cap = get_live_capture()
    if cap is None:
        return jsonify({'error': 'Capture not initialized'}), 400
    return jsonify(cap.stop())


@app.route('/api/live/results')
def live_results():
    cap = get_live_capture()
    if cap is None:
        return jsonify({'error': 'Capture not initialized'}), 400
    limit = int(request.args.get('limit', 50))
    return jsonify({
        'results': cap.get_results(limit),
        'stats': cap.get_stats(),
    })


@app.route('/api/live/stats')
def live_stats():
    cap = get_live_capture()
    if cap is None:
        return jsonify({'error': 'Capture not initialized'}), 400
    return jsonify(cap.get_stats())


@app.route('/api/system-stats')
def system_stats():
    try:
        import psutil
        cpu_percent = psutil.cpu_percent(interval=0.5)
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        net = psutil.net_io_counters()
        uptime_sec = time.time() - psutil.boot_time()
        days = int(uptime_sec // 86400)
        hours = int((uptime_sec % 86400) // 3600)
        mins = int((uptime_sec % 3600) // 60)
        interfaces = []
        addrs = psutil.net_if_addrs()
        stats_if = psutil.net_if_stats()
        for name, addr_list in addrs.items():
            if name in stats_if and stats_if[name].isup:
                ip = None
                for addr in addr_list:
                    if addr.family.name == 'AF_INET':
                        ip = addr.address
                interfaces.append({'name': name, 'ip': ip or 'N/A', 'speed': getattr(stats_if[name], 'speed', 0)})
        processes = []
        for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent', 'status']):
            try:
                info = proc.info
                if info['cpu_percent'] and info['cpu_percent'] > 0:
                    processes.append(info)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        processes.sort(key=lambda x: x.get('cpu_percent', 0), reverse=True)
        return jsonify({
            'cpu': {'percent': cpu_percent, 'count': psutil.cpu_count(), 'freq': getattr(psutil.cpu_freq(), 'current', 0)},
            'memory': {'total': mem.total, 'used': mem.used, 'available': mem.available, 'percent': mem.percent},
            'disk': {'total': disk.total, 'used': disk.used, 'free': disk.free, 'percent': disk.percent},
            'network': {'bytes_sent': net.bytes_sent, 'bytes_recv': net.bytes_recv, 'packets_sent': net.packets_sent, 'packets_recv': net.packets_recv},
            'uptime': {'days': days, 'hours': hours, 'minutes': mins, 'total_seconds': int(uptime_sec)},
            'interfaces': interfaces,
            'top_processes': processes[:10],
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        })
    except ImportError:
        return jsonify({'error': 'psutil not installed'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/dashboard-live')
def dashboard_live():
    try:
        import psutil
        load_model_if_exists()
        cpu_percent = psutil.cpu_percent(interval=0.3)
        mem = psutil.virtual_memory()
        net = psutil.net_io_counters()
        with alert_history_lock:
            alerts = alert_history.copy()
        cap = get_live_capture()
        live_stats_data = cap.get_stats() if cap else None
        recent_alerts = alerts[:10]
        alert_counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
        for a in alerts:
            sev = a.get('severity', 'low')
            if sev in alert_counts:
                alert_counts[sev] += 1
        model_info = {}
        if model_data:
            s = model_data.get('stats', {})
            model_info = {
                'accuracy': s.get('accuracy', 0),
                'fpr': s.get('fpr', 0),
                'f1_score': s.get('f1_score', 0),
                'model_type': model_data.get('model_type', 'unknown'),
            }
        return jsonify({
            'system': {
                'cpu_percent': cpu_percent,
                'memory_percent': mem.percent,
                'memory_used_gb': round(mem.used / (1024**3), 2),
                'memory_total_gb': round(mem.total / (1024**3), 2),
                'net_sent_gb': round(net.bytes_sent / (1024**3), 3),
                'net_recv_gb': round(net.bytes_recv / (1024**3), 3),
            },
            'alerts': {'total': len(alerts), 'counts': alert_counts, 'recent': recent_alerts},
            'live': live_stats_data,
            'model': model_info,
            'timestamp': time.strftime('%H:%M:%S'),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    load_model_if_exists()
    app.run(host='0.0.0.0', port=5000, debug=False)
