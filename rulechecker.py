"""
Checks a telemetry/audit-log row against the attacker patterns listed in the
NSA/CISA Kubernetes Hardening Guide, Table IV (Detection Recommendations).

Two kinds of rows feed this file:
- VM resource telemetry (system_telemetry_4d.csv): cpu/network/disk usage
- Kubernetes audit log + Falco rows: pod/container/account/syscall info

A row is just a dictionary; it doesn't need every field, only whichever
ones are relevant to it, e.g.:

resource_event = {
    "vm_id": "plutovm1",
    "cpu_usage_percent": 2.52,
    "ram_usage_percent": 31.2,
    "network_tx_bytes_per_sec": 12400.0,
    "disk_write_bytes_per_sec": 51200.0,
    "root_disk_usage_percent": 12.9,
}

audit_event = {
    "namespace": "default",
    "pod_name": "web-7d9f-abc12",
    "privileged": False,
    "image": "myorg/web:1.4",
    "image_id": "sha256:abc123",
    "source_ip": "192.168.1.5",
    "pod_ip": "10.1.2.3",
    "username": "jane",
    "user_groups": ["developers"],
    "resource": "pods",
    "verb": "get",
    "host_path": None,
    "mount_path": "/data",
    "syscall": "read",
    "falco_rule": None,
}
"""

CPU_SPIKE_PERCENT = 90.0
RAM_SPIKE_PERCENT = 90.0
NETWORK_TX_SPIKE_BYTES_PER_SEC = 50_000.0
DISK_WRITE_SPIKE_BYTES_PER_SEC = 500_000.0
DISK_USAGE_SPIKE_PERCENT = 90.0

# Allow-list of known-good image -> digest. Fill in with your team's real images.
KNOWN_GOOD_IMAGES = {
    "myorg/web:1.4": "sha256:abc123",
}

TRUSTED_CRONJOB_ACCOUNTS = {"admin"}

ALLOWED_SYSCALLS = {"read", "write", "open", "close"}

HOST_PATHS = {"/", "/etc", "/root", "/var/run/docker.sock"}

ANONYMOUS_USERNAMES = {"system:anonymous", "anonymous"}


def is_resource_spike(event, cpu_limit=CPU_SPIKE_PERCENT, memory_limit=RAM_SPIKE_PERCENT):
    # A sudden spike in CPU/memory can mean a cryptomining attack
    return event.get("cpu_usage_percent", 0) > cpu_limit or event.get("ram_usage_percent", 0) > memory_limit


def is_network_spike(event, tx_limit=NETWORK_TX_SPIKE_BYTES_PER_SEC):
    # A sudden spike in outbound traffic can mean data exfiltration or a C2 beacon
    return event.get("network_tx_bytes_per_sec", 0) > tx_limit


def is_disk_spike(event, write_limit=DISK_WRITE_SPIKE_BYTES_PER_SEC, usage_limit=DISK_USAGE_SPIKE_PERCENT):
    # Heavy writes or a disk filling up can mean ransomware encrypting files
    return (event.get("disk_write_bytes_per_sec", 0) > write_limit
            or event.get("root_disk_usage_percent", 0) > usage_limit)


def is_privileged_container(event):
    # Attackers may run a container with root privileges to escalate access
    return bool(event.get("privileged", False))


def is_unknown_image(event):
    # Attackers may swap in a malicious image with a familiar-looking name
    image = event.get("image")
    image_id = event.get("image_id")
    if image in KNOWN_GOOD_IMAGES:
        return image_id != KNOWN_GOOD_IMAGES[image]
    return False


def is_pod_ip_source(event):
    # A request coming from inside a pod can mean an attacker already
    # has command execution in that pod
    return event.get("source_ip") == event.get("pod_ip")


def is_anonymous_account(event):
    # Attackers may use anonymous accounts to avoid being tracked
    username = event.get("username")
    groups = event.get("user_groups") or []
    return username in ANONYMOUS_USERNAMES or "system:unauthenticated" in groups


def is_bad_volume_mount(event):
    # Attackers may mount a host path to break out of the container
    return event.get("host_path") in HOST_PATHS or event.get("mount_path") in HOST_PATHS


def is_untrusted_cronjob_change(event):
    # Attackers can abuse CronJobs to repeatedly run malware
    if event.get("resource") != "cronjobs":
        return False
    if event.get("verb") not in {"create", "update", "patch"}:
        return False
    return event.get("username") not in TRUSTED_CRONJOB_ACCOUNTS


def is_unusual_syscall(event):
    syscall = event.get("syscall")
    if syscall is None:
        return False
    return syscall not in ALLOWED_SYSCALLS


def is_falco_alert(event):
    # Falco already ran its own (more detailed) rule set, so trust a hit directly
    return bool(event.get("falco_rule"))


def too_many_failed_requests(recent_results, threshold=0.5):
    # recent_results is a list of True/False for an account's last N requests
    if len(recent_results) < 5:
        return False
    fail_rate = recent_results.count(False) / len(recent_results)
    return fail_rate >= threshold


def matches_any_rule(event):
    checks = [
        is_resource_spike(event),
        is_network_spike(event),
        is_disk_spike(event),
        is_privileged_container(event),
        is_unknown_image(event),
        is_pod_ip_source(event),
        is_anonymous_account(event),
        is_bad_volume_mount(event),
        is_untrusted_cronjob_change(event),
        is_unusual_syscall(event),
        is_falco_alert(event),
    ]
    return any(checks)


if __name__ == '__main__':
    normal_event = {
        "vm_id": "plutovm1",
        "cpu_usage_percent": 2.52,
        "ram_usage_percent": 31.2,
        "network_tx_bytes_per_sec": 12400.0,
        "disk_write_bytes_per_sec": 51200.0,
        "root_disk_usage_percent": 12.9,
        "namespace": "default",
        "pod_name": "web-7d9f-abc12",
        "privileged": False,
        "image": "myorg/web:1.4",
        "image_id": "sha256:abc123",
        "source_ip": "192.168.1.5",
        "pod_ip": "10.1.2.3",
        "username": "jane",
        "user_groups": ["developers"],
        "resource": "pods",
        "verb": "get",
        "host_path": None,
        "mount_path": "/data",
        "syscall": "read",
        "falco_rule": None,
    }

    attack_event = {
        "vm_id": "plutovm1",
        "cpu_usage_percent": 97.8,
        "ram_usage_percent": 94.1,
        "network_tx_bytes_per_sec": 150000.0,
        "disk_write_bytes_per_sec": 1900000.0,
        "root_disk_usage_percent": 95.0,
        "namespace": "default",
        "pod_name": "web-7d9f-abc12",
        "privileged": True,
        "image": "myorg/web:1.4",
        "image_id": "sha256:deadbeef",
        "source_ip": "10.1.2.3",
        "pod_ip": "10.1.2.3",
        "username": "system:anonymous",
        "user_groups": ["system:unauthenticated"],
        "resource": "cronjobs",
        "verb": "create",
        "host_path": "/",
        "mount_path": "/",
        "syscall": "ptrace",
        "falco_rule": "Terminal shell in container",
    }

    print("Normal event matches a rule:", matches_any_rule(normal_event))
    print("Attack event matches a rule:", matches_any_rule(attack_event))
