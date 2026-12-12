"""
SOC Anomaly Guard — Live Network Traffic Capture & Analysis
Captures packets from network interface, extracts features, and analyzes with AI model
"""
import os
import sys
import time
import json
import threading
import collections
import numpy as np
from datetime import datetime
import features as featlib

try:
    from scapy.all import sniff, IP, TCP, UDP, ICMP, Raw
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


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




PROTO_MAP = {'TCP': 'TCP', 'UDP': 'UDP', 'ICMP': 'ICMP', 'TCP': 'TCP'}


class FlowTracker:
    def __init__(self, timeout=30):
        self.flows = {}
        self.timeout = timeout
        self.lock = threading.Lock()

    def _flow_key(self, src_ip, dst_ip, src_port, dst_port, proto):
        return f"{src_ip}:{src_port}-{dst_ip}:{dst_port}-{proto}"

    def update(self, src_ip, dst_ip, src_port, dst_port, proto, pkt_len, flags='', direction='forward'):
        key = self._flow_key(src_ip, dst_ip, src_port, dst_port, proto)
        now = time.time()
        with self.lock:
            if key not in self.flows:
                self.flows[key] = {
                    'src_ip': src_ip, 'dst_ip': dst_ip,
                    'src_port': str(src_port), 'dst_port': str(dst_port),
                    'protocol': proto, 'start_time': now, 'last_time': now,
                    'ipkt': 0, 'ibyt': 0, 'opkt': 0, 'obyt': 0,
                    'fwd': 0, 'bwd': 0, 'flags': set(),
                }
            flow = self.flows[key]
            flow['last_time'] = now
            flow['ipkt'] += 1
            flow['ibyt'] += pkt_len
            flow['flags'].update(flags)
            if direction == 'forward':
                flow['fwd'] += 1
            else:
                flow['bwd'] += 1
                flow['opkt'] += 1
                flow['obyt'] += pkt_len
        return flow

    def get_expired_flows(self):
        expired = []
        now = time.time()
        with self.lock:
            for key, flow in list(self.flows.items()):
                if now - flow['last_time'] > self.timeout:
                    expired.append(flow)
                    del self.flows[key]
        return expired

    def get_active_flows(self):
        with self.lock:
            return list(self.flows.values())

    def get_stats(self):
        with self.lock:
            return {
                'active_flows': len(self.flows),
                'total_bytes': sum(f['ibyt'] + f['obyt'] for f in self.flows.values()),
                'total_packets': sum(f['ipkt'] + f['opkt'] for f in self.flows.values()),
            }


def extract_features_from_flow(flow):
    flags = set(flow.get('flags') or [])
    return {
        'td': str(round(flow['last_time'] - flow['start_time'], 3)),
        'sa': flow['src_ip'],
        'da': flow['dst_ip'],
        'sp': flow['src_port'],
        'dp': flow['dst_port'],
        'pr': flow['protocol'],
        '_flag1': 'U' if 'U' in flags else '.',
        '_flag2': 'A' if 'A' in flags else '.',
        '_flag3': 'P' if 'P' in flags else '.',
        '_flag4': 'R' if 'R' in flags else '.',
        '_flag5': 'S' if 'S' in flags else '.',
        '_flag6': 'F' if 'F' in flags else '.',
        'stos': '0',
        'ipkt': str(flow['ipkt']),
        'ibyt': str(flow['ibyt']),
        'sas': '0',
        'das': '0',
    }

def analyze_flow(model_data, flow, threshold=0.5):
    raw = extract_features_from_flow(flow)
    pred = featlib.predict_bundle(model_data, [raw], threshold)[0]
    return {
        'src_ip': flow['src_ip'],
        'dst_ip': flow['dst_ip'],
        'src_port': flow['src_port'],
        'dst_port': flow['dst_port'],
        'protocol': flow['protocol'],
        'duration': round(flow['last_time'] - flow['start_time'], 3),
        'packets': flow['ipkt'],
        'bytes': flow['ibyt'],
        'anomaly_score': pred['attack_score'],
        'is_anomaly': pred['is_attack'],
        'attack_type': pred['attack_type'],
        'attack_type_ar': pred['attack_type_ar'],
        'recommended_action': pred['recommended_action'],
        'severity': pred['severity'],
        'confidence': pred['confidence'],
        'timestamp': datetime.now().strftime('%H:%M:%S'),
    }

class LiveCapture:
    def __init__(self, model_data, threshold=0.5):
        self.model_data = model_data
        self.threshold = threshold
        self.flow_tracker = FlowTracker(timeout=10)
        self.capturing = False
        self.capture_thread = None
        self.results = collections.deque(maxlen=200)
        self.stats = {
            'total_packets': 0,
            'total_flows': 0,
            'anomalies_detected': 0,
            'start_time': None,
            'interface': None,
        }
        self.lock = threading.Lock()

    def get_interfaces(self):
        if not PSUTIL_AVAILABLE:
            return []
        interfaces = []
        addrs = psutil.net_if_addrs()
        stats = psutil.net_if_stats()
        for name, addr_list in addrs.items():
            if name in stats and stats[name].isup:
                ip = None
                for addr in addr_list:
                    if addr.family.name == 'AF_INET':
                        ip = addr.address
                interfaces.append({
                    'name': name,
                    'ip': ip or 'N/A',
                    'is_up': stats[name].isup,
                    'speed': getattr(stats[name], 'speed', 0),
                })
        return interfaces

    def _packet_callback(self, pkt):
        if not pkt.haslayer(IP):
            return
        ip_layer = pkt[IP]
        src_ip = ip_layer.src
        dst_ip = ip_layer.dst
        proto = 'TCP'
        src_port = 0
        dst_port = 0
        flags = []
        pkt_len = len(pkt)

        if pkt.haslayer(TCP):
            proto = 'TCP'
            src_port = pkt[TCP].sport
            dst_port = pkt[TCP].dport
            tcp_flags = pkt[TCP].flags
            if tcp_flags & 0x02: flags.append('S')
            if tcp_flags & 0x10: flags.append('A')
            if tcp_flags & 0x08: flags.append('P')
            if tcp_flags & 0x01: flags.append('F')
            if tcp_flags & 0x04: flags.append('R')
            if tcp_flags & 0x20: flags.append('U')
        elif pkt.haslayer(UDP):
            proto = 'UDP'
            src_port = pkt[UDP].sport
            dst_port = pkt[UDP].dport
        elif pkt.haslayer(ICMP):
            proto = 'ICMP'

        flow = self.flow_tracker.update(
            src_ip, dst_ip, src_port, dst_port, proto, pkt_len, flags, 'forward'
        )

        with self.lock:
            self.stats['total_packets'] += 1

        if time.time() - flow['start_time'] >= 2 and flow['ipkt'] >= 3:
            result = analyze_flow(self.model_data, flow, self.threshold)
            self.results.append(result)
            if result['is_anomaly']:
                with self.lock:
                    self.stats['anomalies_detected'] += 1

    def _capture_loop(self, interface, count):
        try:
            sniff(iface=interface, prn=self._packet_callback,
                  count=count, store=False, timeout=60)
        except Exception as e:
            print(f"Capture error: {e}")

    def start(self, interface=None, count=0):
        if self.capturing:
            return {'error': 'Already capturing'}
        if not SCAPY_AVAILABLE:
            return {'error': 'scapy not installed'}

        self.capturing = True
        self.stats['start_time'] = time.time()
        self.stats['interface'] = interface

        def _run():
            try:
                self._capture_loop(interface, count)
            finally:
                self.capturing = False

        self.capture_thread = threading.Thread(target=_run, daemon=True)
        self.capture_thread.start()
        return {'message': f'Capture started on {interface or "default"}',
                'interface': interface}

    def stop(self):
        self.capturing = False
        return {'message': 'Capture stopped',
                'stats': self.get_stats()}

    def get_results(self, limit=50):
        with self.lock:
            results = list(self.results)[-limit:]
        return results

    def get_stats(self):
        with self.lock:
            elapsed = time.time() - self.stats['start_time'] if self.stats['start_time'] else 0
            return {
                'capturing': self.capturing,
                'interface': self.stats['interface'],
                'total_packets': self.stats['total_packets'],
                'total_flows': self.flow_tracker.get_stats()['active_flows'],
                'anomalies_detected': self.stats['anomalies_detected'],
                'elapsed_seconds': round(elapsed, 1),
                'packets_per_second': round(self.stats['total_packets'] / elapsed, 1) if elapsed > 0 else 0,
            }
