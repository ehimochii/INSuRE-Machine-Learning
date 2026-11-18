
import csv
from datetime import datetime, timedelta, timezone
import requests

PROM_URL = "http://localhost:9090/api/v1/query_range"
OUTPUT_CSV = "minikube_telemetry.csv"

# Configure export window and step resolution
# Match STEP to your Prometheus scrape_interval
END_TIME = datetime.now(timezone.utc)
START_TIME = END_TIME - timedelta(hours=1)
STEP = "30s"

# Optional: filter to a specific namespace
# Example: 'namespace="default",'
# Leave empty for all pods
NS_FILTER = ""

COLUMNS = [
    "vm_id",
    "timestamp",
    "cpu_usage",
    "memory_usage",
    "network_traffic",
    "execution_time",
    "task_type",
    "task_priority",
    "task_status",
]

# Numeric PromQL queries keyed by target CSV column
NUMERIC_QUERIES = {
    # CPU cores used per second across containers in the pod
    "cpu_usage": (
        f'sum by (pod) (rate(container_cpu_usage_seconds_total'
        f'{{{NS_FILTER}pod!="", container!=""}}[5m]))'
    ),

    # Working set RAM in bytes
    "memory_usage": (
        f'sum by (pod) (container_memory_working_set_bytes'
        f'{{{NS_FILTER}pod!="", container!=""}})'
    ),

    # Combined RX + TX network throughput in bytes/sec
    "network_traffic": (
        f'sum by (pod) ('
        f'rate(container_network_receive_bytes_total'
        f'{{{NS_FILTER}pod!=""}}[5m]) + '
        f'rate(container_network_transmit_bytes_total'
        f'{{{NS_FILTER}pod!=""}}[5m]))'
    ),

    # Seconds elapsed since the pod started
    "execution_time": (
        f'max by (pod) (time() - kube_pod_start_time'
        f'{{{NS_FILTER}pod!=""}})'
    ),
}


def query_prometheus(promql: str) -> list:
    params = {
        "query": promql,
        "start": START_TIME.isoformat(),
        "end": END_TIME.isoformat(),
        "step": STEP,
    }

    resp = requests.get(
        PROM_URL,
        params=params,
        timeout=30
    )

    resp.raise_for_status()
    payload = resp.json()

    if payload.get("status") != "success":
        raise RuntimeError(
            f"Prometheus query failed: {payload}"
        )

    return payload["data"]["result"]


def main():
    # Keyed by (unix_timestamp, vm_id) -> row dictionary
    records: dict[tuple[float, str], dict] = {}

    def get_row(ts: float, pod: str) -> dict:
        key = (ts, pod)

        if key not in records:
            row = {col: "" for col in COLUMNS}

            row["vm_id"] = pod
            row["timestamp"] = datetime.fromtimestamp(
                ts, tz=timezone.utc
            ).isoformat()

            records[key] = row

        return records[key]

    # 1. Fetch numeric resource metrics
    for col_name, promql in NUMERIC_QUERIES.items():
        print(f"Fetching {col_name}...")

        for series in query_prometheus(promql):
            pod = (
                series["metric"].get("pod")
                or series["metric"].get("pod_name")
            )

            if not pod:
                continue

            for ts, val in series["values"]:
                get_row(float(ts), pod)[col_name] = val

    # 2. Fetch task_status from active pod phase
    # Running, Pending, Succeeded, Failed
    print("Fetching task_status...")

    for series in query_prometheus(
        f'kube_pod_status_phase{{{NS_FILTER}pod!=""}} == 1'
    ):
        pod = series["metric"].get("pod")
        phase = series["metric"].get("phase", "")

        if not pod:
            continue

        for ts, _ in series["values"]:
            get_row(float(ts), pod)["task_status"] = phase

    # 3. Fetch task_type and task_priority
    print("Fetching task_type and task_priority...")

    for series in query_prometheus(
        f'kube_pod_info{{{NS_FILTER}pod!=""}}'
    ):
        metric = series["metric"]
        pod = metric.get("pod")

        if not pod:
            continue

        controller_kind = metric.get("created_by_kind", "")
        priority_class = metric.get("priority_class", "")

        for ts, _ in series["values"]:
            row = get_row(float(ts), pod)

            if controller_kind:
                row["task_type"] = controller_kind

            if priority_class:
                row["task_priority"] = priority_class

    # 4. Override task_type and task_priority
    # if explicit custom Pod labels exist
    for series in query_prometheus(
        f'kube_pod_labels{{{NS_FILTER}pod!=""}}'
    ):
        metric = series["metric"]
        pod = metric.get("pod")

        if not pod:
            continue

        custom_type = metric.get("label_task_type", "")
        custom_priority = metric.get(
            "label_task_priority", ""
        )

        if custom_type or custom_priority:
            for ts, _ in series["values"]:
                row = get_row(float(ts), pod)

                if custom_type:
                    row["task_type"] = custom_type

                if custom_priority:
                    row["task_priority"] = custom_priority

    # 5. Write sorted rows to CSV
    sorted_keys = sorted(
        records.keys(),
        key=lambda k: (k[0], k[1])
    )

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=COLUMNS
        )

        writer.writeheader()

        for key in sorted_keys:
            writer.writerow(records[key])

    print(
        f"Wrote {len(sorted_keys)} rows to {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()
