"""
soc_integrations.py — SIEM / SOAR / XDR connectors for SOC Anomaly Guard
=======================================================================
Each connector accepts the native event/alert envelope of the target
platform, normalises it into the model's feature space, scores it with the
RF+IF ensemble, and returns a response shaped the way that platform expects
(so it can be dropped straight into a playbook / enrichment step).

Public API used by app.py:
    _predict_event(model_data, event: dict, threshold: float) -> dict
    process_siem / process_splunk / process_qradar / process_sentinel /
    process_chronicle / process_soar / process_xsoar / process_swimlane /
    process_xdr / process_crowdstrike / process_defender /
    process_sentinelone  ->  (payload: dict, http_status: int)

Every process_* returns ({'error': ...}, 4xx) on bad input, otherwise
(payload, 200). No external dependencies beyond numpy.
"""
from __future__ import annotations

import time

import numpy as np
import features as featlib

# ── Field aliases: model feature name -> platform field names ─────────────
# The bundled model uses nfdump/silk-style short column names (td, sp, dp,
# pr, ipkt, ibyt, ...). SIEM/XDR products use their own naming, so we map
# the ones that actually carry signal. Anything unmapped falls back to 0 /
# the encoder's <unknown> bucket, exactly like the interactive predictor.
FIELD_ALIASES = {
    'td':   ['duration', 'flow_duration', 'FlowDuration', 'event_duration',
             'elapsed', 'event.duration'],
    'sp':   ['src_port', 'source_port', 'SourcePort', 'sourcePort', 'sport',
             'local_port', 'LocalPort', 'source.port', 'Source Port'],
    'dp':   ['dst_port', 'dest_port', 'destination_port', 'DestinationPort',
             'destinationPort', 'dport', 'remote_port', 'RemotePort',
             'destination.port', 'Destination Port'],
    'pr':   ['protocol', 'proto', 'ProtocolName', 'network.transport',
             'Protocol', 'transport'],
    'ipkt': ['packets_in', 'in_packets', 'PacketsReceived', 'bwd_packets',
             'destination.packets', 'received_packets'],
    'ibyt': ['bytes_in', 'in_bytes', 'BytesReceived', 'received_bytes',
             'destination.bytes'],
    'opkt': ['packets_out', 'out_packets', 'PacketsSent', 'fwd_packets',
             'source.packets', 'sent_packets'],
    'obyt': ['bytes_out', 'out_bytes', 'BytesSent', 'sent_bytes',
             'source.bytes'],
    'sa':   ['src_ip', 'source_ip', 'srcip', 'src', 'SourceIp',
             'sourceAddress', 'local_ip', 'LocalIP', 'source.ip'],
    'da':   ['dst_ip', 'destination_ip', 'dstip', 'dst', 'DestinationIp',
             'destinationAddress', 'remote_ip', 'RemoteIP', 'destination.ip'],
    'ra':   ['router_ip'],
    'nh':   ['next_hop'],
    'ismc': ['src_mac', 'source_mac', 'SourceMac', 'source.mac'],
    'idmc': ['dst_mac', 'destination_mac', 'DestinationMac', 'destination.mac'],
    'tr':   ['timestamp', 'event_time', 'TimeGenerated', '_time', '@timestamp'],
    'sas':  ['src_asn', 'source_asn', 'source.as.number'],
    'das':  ['dst_asn', 'destination_asn', 'destination.as.number'],
    '_in':  ['in_iface', 'input_interface', 'ingress_interface'],
    'out':  ['out_iface', 'output_interface', 'egress_interface'],
    'stos': ['tos', 'src_tos', 'ip_tos'],
    'dtos': ['dst_tos'],
    '_dir': ['direction', 'flow_direction', 'network.direction'],
    'cl':   ['client_latency'],
    'sl':   ['server_latency'],
    'al':   ['app_latency'],
    'eng':  ['engine_id', 'exporter'],
    'fwd':  ['forwarding_status'],
    'svln': ['src_vlan', 'source_vlan'],
    'dvln': ['dst_vlan', 'destination_vlan'],
}

# TCP flag string (e.g. ".AP.SF") → the six per-flag columns the model wants.
TCP_FLAG_FIELDS = ['_flag1', '_flag2', '_flag3', '_flag4', '_flag5', '_flag6']
FLAG_SOURCE_KEYS = ['flags', 'tcp_flags', 'TcpFlags', 'tcp.flags',
                    'network.tcp.flags']

SEVERITY_ORDER = {'low': 0, 'medium': 1, 'high': 2, 'critical': 3}


def _flatten(obj, prefix='', out=None, depth=0):
    """Flatten nested SIEM JSON so `a.b.c` and `c` are both reachable."""
    if out is None:
        out = {}
    if depth > 6 or not isinstance(obj, dict):
        return out
    for k, v in obj.items():
        key = f'{prefix}{k}'
        if isinstance(v, dict):
            _flatten(v, key + '.', out, depth + 1)
        elif isinstance(v, list):
            out[key] = v
        else:
            out[key] = v
            if key != k and k not in out:
                out[k] = v
    return out


def _lookup(flat: dict, feature: str):
    """Resolve one model feature from an arbitrary platform event."""
    if feature in flat:
        return flat[feature]
    norm = feature.lower().replace(' ', '').replace('_', '')
    for k, v in flat.items():
        if str(k).lower().replace(' ', '').replace('_', '') == norm:
            return v
    for alias in FIELD_ALIASES.get(feature, []):
        if alias in flat:
            return flat[alias]
        an = alias.lower().replace(' ', '').replace('_', '')
        for k, v in flat.items():
            if str(k).lower().replace(' ', '').replace('_', '') == an:
                return v
    return None


def _expand_flags(flat: dict) -> None:
    """Turn a "​.AP.SF"-style flag string into _flag1.._flag6 entries."""
    for key in FLAG_SOURCE_KEYS:
        raw = flat.get(key)
        if raw is None:
            continue
        s = str(raw).strip()
        if len(s) >= 6:
            for i, ch in enumerate(s[:6]):
                flat.setdefault(TCP_FLAG_FIELDS[i], ch)
        return


def _severity(score: float, is_anomaly: bool) -> str:
    if not is_anomaly:
        return 'low'
    if score > 0.95:
        return 'critical'
    if score > 0.8:
        return 'high'
    if score > 0.6:
        return 'medium'
    return 'low'


def _event_to_raw(event) -> tuple[dict, float]:
    flat = _flatten(event if isinstance(event, dict) else {'value': event})
    _expand_flags(flat)
    raw = {}
    for name in featlib.RAW_INPUT_NAMES:
        val = _lookup(flat, name)
        if val is not None:
            raw[name] = val
    coverage = len(raw) / max(1, len(featlib.RAW_INPUT_NAMES))
    return raw, coverage


def _predict_event(model_data: dict, event: dict, threshold: float = 0.5) -> dict:
    """Score a single normalised event. Never raises."""
    try:
        raw, coverage = _event_to_raw(event)
        pred = featlib.predict_bundle(model_data, [raw], threshold)[0]
    except Exception as exc:                       # noqa: BLE001
        return {'anomaly_score': 0.0, 'is_anomaly': False, 'severity': 'low',
                'label': 'Unknown', 'confidence': 0.0, 'field_coverage': 0.0,
                'error': str(exc)}
    pred['anomaly_score'] = pred['attack_score']
    pred['is_anomaly'] = pred['is_attack']
    pred['label'] = 'Attack' if pred['is_attack'] else 'Normal'
    pred['field_coverage'] = round(coverage, 3)
    return pred


def _predict_many(model_data: dict, events: list, threshold: float) -> list:
    raw_rows, coverages = [], []
    for event in events:
        raw, cov = _event_to_raw(event)
        raw_rows.append(raw)
        coverages.append(cov)
    try:
        preds = featlib.predict_bundle(model_data, raw_rows, threshold)
    except Exception:                              # noqa: BLE001
        return [_predict_event(model_data, e, threshold) for e in events]
    out = []
    for pred, cov in zip(preds, coverages):
        pred['anomaly_score'] = pred['attack_score']
        pred['is_anomaly'] = pred['is_attack']
        pred['label'] = 'Attack' if pred['is_attack'] else 'Normal'
        pred['field_coverage'] = round(cov, 3)
        out.append(pred)
    return out


def _pick_events(data: dict, *keys) -> list:
    """Extract the event list from a platform envelope, tolerating shapes."""
    for k in keys:
        v = data.get(k)
        if isinstance(v, list) and v:
            return v
        if isinstance(v, dict) and v:
            return [v]
    control = {'threshold', 'min_severity', 'csrf_token', 'platform'}
    bare = {k: v for k, v in data.items() if k not in control}
    return [bare] if bare else []


def _verdict(results: list) -> dict:
    """Aggregate a batch into a triage verdict (the FP-reduction payoff)."""
    total = len(results)
    anomalies = [r for r in results if r['is_anomaly']]
    worst = 'low'
    for r in anomalies:
        if SEVERITY_ORDER[r['severity']] > SEVERITY_ORDER[worst]:
            worst = r['severity']
    max_score = max((r['anomaly_score'] for r in results), default=0.0)
    if not anomalies:
        verdict, action = 'false_positive', 'close'
    elif worst == 'critical':
        verdict, action = 'true_positive', 'escalate'
    elif worst == 'high':
        verdict, action = 'true_positive', 'investigate'
    else:
        verdict, action = 'suspicious', 'monitor'
    return {
        'verdict': verdict,
        'recommended_action': action,
        'risk_level': worst,
        'max_anomaly_score': round(float(max_score), 4),
        'anomalies': len(anomalies),
        'events_evaluated': total,
        'false_positive_probability': round(1.0 - float(max_score), 4),
        'analysed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'engine': 'SOC IDS v2 LightGBM binary+multiclass',
    }


# ═══════════════════════════════════════════════════════════════════════
# GENERIC SIEM
# ═══════════════════════════════════════════════════════════════════════
def process_siem(model_data, data, threshold=0.5):
    events = _pick_events(data, 'events', 'event', 'alerts', 'logs')
    if not events:
        return {'error': 'No events supplied'}, 400
    res = _predict_many(model_data, events, threshold)
    return {
        'platform': 'generic-siem',
        'threshold': threshold,
        'results': [dict(r, event_index=i) for i, r in enumerate(res)],
        'summary': _verdict(res),
    }, 200


# ═══════════════════════════════════════════════════════════════════════
# SPLUNK ES  (search results: {"results":[{...}]})
# ═══════════════════════════════════════════════════════════════════════
def process_splunk(model_data, data, threshold=0.5):
    events = _pick_events(data, 'results', 'events', 'result')
    if not events:
        return {'error': 'No Splunk results supplied'}, 400
    res = _predict_many(model_data, events, threshold)
    summary = _verdict(res)
    return {
        'platform': 'splunk-es',
        'threshold': threshold,
        # Splunk-friendly flat rows for | table
        'results': [{
            '_index': i,
            'anomaly_score': r['anomaly_score'],
            'is_anomaly': int(r['is_anomaly']),
            'urgency': r['severity'],
            'ml_verdict': r['label'],
        } for i, r in enumerate(res)],
        'notable_event': {
            'urgency': summary['risk_level'],
            'status': 'closed' if summary['verdict'] == 'false_positive' else 'new',
            'disposition': summary['verdict'],
            'next_step': summary['recommended_action'],
        },
        'summary': summary,
    }, 200


# ═══════════════════════════════════════════════════════════════════════
# IBM QRADAR  (offense envelope)
# ═══════════════════════════════════════════════════════════════════════
QRADAR_MAGNITUDE = {'low': 3, 'medium': 5, 'high': 8, 'critical': 10}


def process_qradar(model_data, data, threshold=0.5):
    offense = data.get('offense') if isinstance(data.get('offense'), dict) else {}
    events = _pick_events(data, 'events', 'payload', 'offense')
    if not events:
        return {'error': 'No QRadar events supplied'}, 400
    res = _predict_many(model_data, events, threshold)
    summary = _verdict(res)
    return {
        'platform': 'ibm-qradar',
        'offense_id': offense.get('id') or data.get('offense_id'),
        'threshold': threshold,
        'magnitude': QRADAR_MAGNITUDE[summary['risk_level']],
        'credibility': min(10, int(summary['max_anomaly_score'] * 10) + 1),
        'relevance': QRADAR_MAGNITUDE[summary['risk_level']],
        'closing_reason': ('False Positive, Tuned'
                           if summary['verdict'] == 'false_positive' else None),
        'results': [dict(r, event_index=i) for i, r in enumerate(res)],
        'summary': summary,
    }, 200


# ═══════════════════════════════════════════════════════════════════════
# MICROSOFT SENTINEL  (incident + entities, KQL rows)
# ═══════════════════════════════════════════════════════════════════════
SENTINEL_SEVERITY = {'low': 'Low', 'medium': 'Medium',
                     'high': 'High', 'critical': 'High'}


def process_sentinel(model_data, data, threshold=0.5):
    events = _pick_events(data, 'rows', 'entities', 'events', 'properties',
                          'incident')
    if not events:
        return {'error': 'No Sentinel rows supplied'}, 400
    res = _predict_many(model_data, events, threshold)
    summary = _verdict(res)
    closed = summary['verdict'] == 'false_positive'
    return {
        'platform': 'microsoft-sentinel',
        'incident_id': data.get('incident_id') or data.get('IncidentNumber'),
        'threshold': threshold,
        'properties': {
            'severity': SENTINEL_SEVERITY[summary['risk_level']],
            'status': 'Closed' if closed else 'Active',
            'classification': 'FalsePositive' if closed else 'TruePositive',
            'classificationReason': ('InaccurateData' if closed
                                     else 'SuspiciousActivity'),
            'classificationComment': (
                f"SOC Anomaly Guard score {summary['max_anomaly_score']} "
                f"→ {summary['verdict']}"),
        },
        'results': [dict(r, event_index=i) for i, r in enumerate(res)],
        'summary': summary,
    }, 200


# ═══════════════════════════════════════════════════════════════════════
# GOOGLE CHRONICLE  (UDM events)
# ═══════════════════════════════════════════════════════════════════════
def process_chronicle(model_data, data, threshold=0.5):
    events = _pick_events(data, 'events', 'udm_events', 'udm', 'detections')
    if not events:
        return {'error': 'No Chronicle UDM events supplied'}, 400
    norm = [e.get('udm', e) if isinstance(e, dict) else e for e in events]
    res = _predict_many(model_data, norm, threshold)
    summary = _verdict(res)
    return {
        'platform': 'google-chronicle',
        'threshold': threshold,
        'detection': {
            'rule_name': 'soc_anomaly_guard_ml',
            'severity': summary['risk_level'].upper(),
            'outcome': summary['verdict'],
            'risk_score': int(summary['max_anomaly_score'] * 100),
        },
        'results': [dict(r, event_index=i) for i, r in enumerate(res)],
        'summary': summary,
    }, 200


# ═══════════════════════════════════════════════════════════════════════
# SOAR FAMILY — playbook-shaped responses
# ═══════════════════════════════════════════════════════════════════════
def _soar_core(model_data, data, threshold):
    events = _pick_events(data, 'artifacts', 'events', 'alert', 'container',
                          'incident', 'record')
    if not events:
        return None, ({'error': 'No SOAR artifacts supplied'}, 400)
    norm = [e.get('cef', e.get('data', e)) if isinstance(e, dict) else e
            for e in events]
    res = _predict_many(model_data, norm, threshold)
    return (res, _verdict(res)), None


def process_soar(model_data, data, threshold=0.5):
    """Splunk SOAR (Phantom) — container/artifact enrichment."""
    core, err = _soar_core(model_data, data, threshold)
    if err:
        return err
    res, summary = core
    close = summary['verdict'] == 'false_positive'
    return {
        'platform': 'splunk-soar',
        'threshold': threshold,
        'container': {
            'severity': summary['risk_level'],
            'status': 'closed' if close else 'open',
            'sensitivity': 'green' if close else 'amber',
            'label': 'events',
        },
        'playbook': {
            'action': summary['recommended_action'],
            'block_indicators': summary['risk_level'] in ('high', 'critical'),
            'notify_tier2': summary['risk_level'] == 'critical',
            'auto_close': close,
        },
        'artifacts': [dict(r, artifact_index=i) for i, r in enumerate(res)],
        'summary': summary,
    }, 200


def process_xsoar(model_data, data, threshold=0.5):
    """Palo Alto Cortex XSOAR — War Room entry + context outputs."""
    core, err = _soar_core(model_data, data, threshold)
    if err:
        return err
    res, summary = core
    close = summary['verdict'] == 'false_positive'
    xsoar_sev = {'low': 1, 'medium': 2, 'high': 3, 'critical': 4}
    return {
        'platform': 'cortex-xsoar',
        'threshold': threshold,
        'Type': 1,
        'ContentsFormat': 'json',
        'HumanReadable': (
            '### SOC Anomaly Guard\n'
            '|Verdict|Risk|Score|Events|Anomalies|\n|---|---|---|---|---|\n'
            f"|{summary['verdict']}|{summary['risk_level']}|"
            f"{summary['max_anomaly_score']}|{summary['events_evaluated']}|"
            f"{summary['anomalies']}|"),
        'EntryContext': {
            'SOCAnomalyGuard': {
                'incident_id': data.get('incident_id'),
                'verdict': summary['verdict'],
                'severity': xsoar_sev[summary['risk_level']],
                'score': summary['max_anomaly_score'],
                'close_incident': close,
                'close_reason': 'False Positive' if close else None,
            }
        },
        'results': [dict(r, artifact_index=i) for i, r in enumerate(res)],
        'summary': summary,
    }, 200


def process_swimlane(model_data, data, threshold=0.5):
    """Swimlane — record field patch."""
    core, err = _soar_core(model_data, data, threshold)
    if err:
        return err
    res, summary = core
    close = summary['verdict'] == 'false_positive'
    return {
        'platform': 'swimlane',
        'threshold': threshold,
        'record_id': data.get('record_id') or data.get('id'),
        'values': {
            'ML Verdict': summary['verdict'],
            'ML Risk Level': summary['risk_level'],
            'ML Score': summary['max_anomaly_score'],
            'FP Probability': summary['false_positive_probability'],
            'Status': 'Closed' if close else 'In Progress',
            'Assigned Tier': 'Tier 1' if close else (
                'Tier 3' if summary['risk_level'] == 'critical' else 'Tier 2'),
        },
        'results': [dict(r, artifact_index=i) for i, r in enumerate(res)],
        'summary': summary,
    }, 200


# ═══════════════════════════════════════════════════════════════════════
# XDR FAMILY — endpoint/telemetry detections
# ═══════════════════════════════════════════════════════════════════════
def _xdr_core(model_data, data, threshold, *keys):
    events = _pick_events(data, *keys)
    if not events:
        return None, ({'error': 'No XDR detections supplied'}, 400)
    res = _predict_many(model_data, events, threshold)
    return (res, _verdict(res)), None


def process_xdr(model_data, data, threshold=0.5):
    """Vendor-neutral XDR telemetry scoring."""
    core, err = _xdr_core(model_data, data, threshold,
                          'detections', 'events', 'telemetry', 'alerts')
    if err:
        return err
    res, summary = core
    return {
        'platform': 'generic-xdr',
        'threshold': threshold,
        'detections': [dict(r, detection_index=i) for i, r in enumerate(res)],
        'response': {
            'isolate_host': summary['risk_level'] == 'critical',
            'kill_process': summary['risk_level'] in ('high', 'critical'),
            'suppress_alert': summary['verdict'] == 'false_positive',
        },
        'summary': summary,
    }, 200


def process_crowdstrike(model_data, data, threshold=0.5):
    """CrowdStrike Falcon — detects/behaviors envelope."""
    core, err = _xdr_core(model_data, data, threshold,
                          'behaviors', 'resources', 'detections', 'events')
    if err:
        return err
    res, summary = core
    cs_sev = {'low': 20, 'medium': 50, 'high': 70, 'critical': 90}
    close = summary['verdict'] == 'false_positive'
    return {
        'platform': 'crowdstrike-falcon',
        'threshold': threshold,
        'detection_id': data.get('detection_id'),
        'max_severity': cs_sev[summary['risk_level']],
        'max_severity_displayname': summary['risk_level'].capitalize(),
        'status': 'false_positive' if close else 'in_progress',
        'assigned_to_name': 'Tier 1' if close else 'Tier 2',
        'containment_recommended': summary['risk_level'] == 'critical',
        'behaviors': [dict(r, behavior_index=i) for i, r in enumerate(res)],
        'summary': summary,
    }, 200


def process_defender(model_data, data, threshold=0.5):
    """Microsoft Defender XDR — alert + evidence envelope."""
    core, err = _xdr_core(model_data, data, threshold,
                          'evidence', 'alerts', 'events', 'deviceEvents')
    if err:
        return err
    res, summary = core
    close = summary['verdict'] == 'false_positive'
    return {
        'platform': 'microsoft-defender-xdr',
        'threshold': threshold,
        'alertId': data.get('alertId') or data.get('id'),
        'severity': SENTINEL_SEVERITY[summary['risk_level']],
        'status': 'Resolved' if close else 'InProgress',
        'determination': 'NotMalicious' if close else 'Malware',
        'classification': 'FalsePositive' if close else 'TruePositive',
        'recommendedActions': (
            ['Suppress rule', 'Tune detection'] if close else
            ['Isolate device', 'Run antivirus scan', 'Collect package']
            if summary['risk_level'] == 'critical' else
            ['Investigate device timeline']),
        'evidence': [dict(r, evidence_index=i) for i, r in enumerate(res)],
        'summary': summary,
    }, 200


def process_sentinelone(model_data, data, threshold=0.5):
    """SentinelOne — threats envelope (data[] of threatInfo)."""
    core, err = _xdr_core(model_data, data, threshold,
                          'data', 'threats', 'events', 'alerts')
    if err:
        return err
    res, summary = core
    close = summary['verdict'] == 'false_positive'
    return {
        'platform': 'sentinelone',
        'threshold': threshold,
        'threatInfo': {
            'threatId': data.get('threat_id') or data.get('id'),
            'confidenceLevel': ('suspicious'
                                if summary['verdict'] == 'suspicious'
                                else ('benign' if close else 'malicious')),
            'analystVerdict': 'false_positive' if close else 'true_positive',
            'incidentStatus': 'resolved' if close else 'in_progress',
            'mitigationStatus': 'not_mitigated' if close else 'mitigated',
            'riskScore': int(summary['max_anomaly_score'] * 100),
        },
        'mitigation_actions': ([] if close else
                               ['quarantine', 'kill']
                               if summary['risk_level'] in ('high', 'critical')
                               else ['monitor']),
        'data': [dict(r, threat_index=i) for i, r in enumerate(res)],
        'summary': summary,
    }, 200


# Registry consumed by the Connectors page and API-key integrations.
CONNECTORS = {
    'siem': process_siem, 'splunk': process_splunk, 'qradar': process_qradar,
    'sentinel': process_sentinel, 'chronicle': process_chronicle,
    'soar': process_soar, 'xsoar': process_xsoar, 'swimlane': process_swimlane,
    'xdr': process_xdr, 'crowdstrike': process_crowdstrike,
    'defender': process_defender, 'sentinelone': process_sentinelone,
}
