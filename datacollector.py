import csv
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

PROM_BASE_URL = os.getenv('PROM_BASE_URL', 'http://localhost:9090/api/v1').rstrip('/')
DAYS = 4
STEP_SECONDS = 30
CHUNK_SECONDS = 86400
OUTPUT_DIR = Path(__file__).resolve().parent
SESSION = requests.Session()

NODE_QUERIES = {
    'cpu_usage_percent': '100 * (1 - avg by (instance) (rate(node_cpu_seconds_total{mode="idle"}[2m])))',
    'cpu_user_percent': '100 * avg by (instance) (rate(node_cpu_seconds_total{mode="user"}[2m]))',
    'cpu_system_percent': '100 * avg by (instance) (rate(node_cpu_seconds_total{mode="system"}[2m]))',
    'cpu_iowait_percent': '100 * avg by (instance) (rate(node_cpu_seconds_total{mode="iowait"}[2m]))',
    'load_1m': 'max by (instance) (node_load1)',
    'context_switches_per_sec': 'sum by (instance) (rate(node_context_switches_total[2m]))',
    'ram_total_bytes': 'max by (instance) (node_memory_MemTotal_bytes)',
    'ram_used_bytes': 'max by (instance) (node_memory_MemTotal_bytes - node_memory_MemAvailable_bytes)',
    'ram_available_bytes': 'max by (instance) (node_memory_MemAvailable_bytes)',
    'ram_usage_percent': 'max by (instance) (100 * (1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes))',
    'network_rx_bytes_per_sec': 'sum by (instance) (rate(node_network_receive_bytes_total{device!="lo"}[2m]))',
    'network_tx_bytes_per_sec': 'sum by (instance) (rate(node_network_transmit_bytes_total{device!="lo"}[2m]))',
    'network_total_bytes_per_sec': 'sum by (instance) (rate(node_network_receive_bytes_total{device!="lo"}[2m]) + rate(node_network_transmit_bytes_total{device!="lo"}[2m]))',
    'disk_read_bytes_per_sec': 'sum by (instance) (rate(node_disk_read_bytes_total[2m]))',
    'disk_write_bytes_per_sec': 'sum by (instance) (rate(node_disk_written_bytes_total[2m]))',
    'root_disk_usage_percent': '100 * (1 - max by (instance) (node_filesystem_avail_bytes{mountpoint="/"}) / max by (instance) (node_filesystem_size_bytes{mountpoint="/"}))',
}

# Use namespace + pod as identity to avoid collisions across namespaces.
# A pod may be recreated with the same name; pod_uid is included when available.
POD_QUERIES = {
    'cpu_usage_cores': 'sum by (namespace, pod) (rate(container_cpu_usage_seconds_total{pod!="",container!="",container!="POD"}[5m]))',
    'memory_working_set_bytes': 'sum by (namespace, pod) (container_memory_working_set_bytes{pod!="",container!="",container!="POD"})',
    'network_rx_bytes_per_sec': 'sum by (namespace, pod) (rate(container_network_receive_bytes_total{pod!=""}[5m]))',
    'network_tx_bytes_per_sec': 'sum by (namespace, pod) (rate(container_network_transmit_bytes_total{pod!=""}[5m]))',
    'execution_time_seconds': 'max by (namespace, pod) (clamp_min(time() - kube_pod_start_time{pod!=""}, 0))',
}

POD_METADATA_QUERIES = {
    'task_status': 'kube_pod_status_phase{pod!=""} == 1',
    'pod_info': 'kube_pod_info{pod!=""}',
    'pod_labels': 'kube_pod_labels{pod!=""}',
    'pod_owner': 'kube_pod_owner{pod!="",owner_is_controller="true"}',
    'pod_priority': 'kube_pod_spec_priority{pod!=""}',
}


def request_json(endpoint, params):
    response = SESSION.get(f'{PROM_BASE_URL}/{endpoint}', params=params, timeout=90)
    response.raise_for_status()
    payload = response.json()
    if payload.get('status') != 'success':
        raise RuntimeError(f'Prometheus error: {payload}')
    return payload['data']['result']


def query_range(query, start, end):
    # Non-overlapping aligned chunks, so boundary timestamps are not duplicated.
    chunk_points = CHUNK_SECONDS // STEP_SECONDS
    current = start
    while current <= end:
        chunk_end = min(current + chunk_points * STEP_SECONDS, end)
        series = request_json('query_range', {
            'query': query, 'start': current, 'end': chunk_end,
            'step': f'{STEP_SECONDS}s',
        })
        for item in series:
            yield item
        current = chunk_end + STEP_SECONDS


def clean_value(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else ''
    except (ValueError, TypeError):
        return ''


def timestamp_string(ts):
    return datetime.fromtimestamp(float(ts), timezone.utc).isoformat()


def write_csv(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])
    print(f'Wrote {len(rows):,} rows to {path}')


def collect_node(start, end):
    print('\nCollecting node metrics...')
    names = {}
    try:
        for item in request_json('query', {'query': 'node_uname_info'}):
            metric = item['metric']
            if metric.get('instance') and metric.get('nodename'):
                names[metric['instance']] = metric['nodename']
    except (requests.RequestException, RuntimeError) as exc:
        print(f'Node name lookup unavailable: {exc}')

    columns = ['vm_id', 'instance', 'timestamp', *NODE_QUERIES]
    rows = {}
    for column, query in NODE_QUERIES.items():
        count = 0
        try:
            for series in query_range(query, start, end):
                instance = series['metric'].get('instance', 'unknown')
                for ts, value in series.get('values', []):
                    key = (float(ts), instance)
                    if key not in rows:
                        rows[key] = dict.fromkeys(columns, '')
                        rows[key].update(vm_id=names.get(instance, instance), instance=instance,
                                         timestamp=timestamp_string(ts))
                    rows[key][column] = clean_value(value)
                    count += 1
            print(f'  {column}: {count:,} samples')
        except (requests.RequestException, RuntimeError) as exc:
            print(f'  WARNING {column}: {exc}')
    write_csv(OUTPUT_DIR / 'system_telemetry_4d.csv', columns, rows)


def collect_pods(start, end):
    print('\nCollecting pod metrics...')
    columns = [
        'vm_id', 'namespace', 'pod', 'pod_uid', 'timestamp',
        *POD_QUERIES,
        'task_type', 'task_priority', 'task_priority_value', 'task_status',
    ]
    rows = {}

    def row_for(ts, metric):
        namespace, pod = metric.get('namespace', ''), metric.get('pod', '')
        if not pod:
            return None
        key = (float(ts), namespace, pod)
        if key not in rows:
            rows[key] = dict.fromkeys(columns, '')
            rows[key].update(vm_id=f'{namespace}/{pod}', namespace=namespace,
                             pod=pod, timestamp=timestamp_string(ts))
        return rows[key]

    for column, query in POD_QUERIES.items():
        count = 0
        try:
            for series in query_range(query, start, end):
                for ts, value in series.get('values', []):
                    row = row_for(ts, series['metric'])
                    if row is not None:
                        row[column] = clean_value(value)
                        count += 1
            print(f'  {column}: {count:,} samples')
        except (requests.RequestException, RuntimeError) as exc:
            print(f'  WARNING {column}: {exc}')

    for kind, query in POD_METADATA_QUERIES.items():
        count = 0
        try:
            for series in query_range(query, start, end):
                metric = series['metric']
                for ts, value in series.get('values', []):
                    row = row_for(ts, metric)
                    if row is None:
                        continue
                    if kind == 'task_status':
                        row['task_status'] = metric.get('phase', '')
                    elif kind == 'pod_info':
                        row['pod_uid'] = metric.get('uid', row['pod_uid'])
                        row['task_priority'] = metric.get('priority_class', row['task_priority'])
                    elif kind == 'pod_labels':
                        row['task_type'] = metric.get('label_task_type', row['task_type'])
                        row['task_priority'] = metric.get('label_task_priority', row['task_priority'])
                    elif kind == 'pod_owner' and not row['task_type']:
                        row['task_type'] = metric.get('owner_kind', '')
                    elif kind == 'pod_priority':
                        row['task_priority_value'] = clean_value(value)
                    count += 1
            print(f'  {kind}: {count:,} samples')
        except (requests.RequestException, RuntimeError) as exc:
            print(f'  WARNING {kind}: {exc}')

    write_csv(OUTPUT_DIR / 'pod_telemetry_4d.csv', columns, rows)


def main():
    now = int(datetime.now(timezone.utc).timestamp())
    end = now - now % STEP_SECONDS
    start = end - DAYS * 86400
    print(f'Prometheus: {PROM_BASE_URL}')
    print(f'Window: {timestamp_string(start)} to {timestamp_string(end)}')
    try:
        request_json('query', {'query': 'up'})
    except (requests.RequestException, RuntimeError) as exc:
        raise SystemExit(f'Cannot reach Prometheus: {exc}') from exc
    collect_node(start, end)
    collect_pods(start, end)
    print('\nFinished. Empty fields mean metrics or labels were unavailable.')


if __name__ == '__main__':
    main()
