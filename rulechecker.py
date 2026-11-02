"""
Checks a Kubernetes event against the attacker patterns listed in the
NSA/CISA Kubernetes Hardening Guide, Table IV (Detection Recommendations).

An event is just a dictionary with info about one logged action, like:

event = {
    "pod_ip": "10.1.2.3",
    "image": "myorg/web:1.4",
    "image_digest": "sha256:abc123",
    "privileged": False,
    "run_as_root": False,
    "volume_mounts": ["/data"],
    "account": "jane",
    "account_type": "user",
    "source_ip": "192.168.1.5",
    "cpu": 0.41,
    "memory": 0.34,
    "cronjob_change": False,
    "syscall": "read",
}
"""

KNOWN_GOOD_IMAGES = {
    "myorg/web:1.4": "sha256:abc123",
}

TRUSTED_CRONJOB_ACCOUNTS = {"admin"}

ALLOWED_SYSCALLS = {"read", "write", "open", "close"}

HOST_PATHS = {"/", "/etc", "/root", "/var/run/docker.sock"}


def is_privileged_container(event):
    # Attackers may run a container with root privileges to escalate access
    return event.get("privileged", False) or event.get("run_as_root", False)


def is_unknown_image(event):
    # Attackers may swap in a malicious image with a familiar-looking name
    image = event.get("image")
    digest = event.get("image_digest")
    if image in KNOWN_GOOD_IMAGES:
        return digest != KNOWN_GOOD_IMAGES[image]
    return False


def is_pod_ip_source(event):
    # A request coming from inside a pod can mean an attacker already
    # has command execution in that pod
    return event.get("source_ip") == event.get("pod_ip")


def is_anonymous_account(event):
    # Attackers may use anonymous accounts to avoid being tracked
    return event.get("account_type") == "anonymous"


def is_resource_spike(event, cpu_limit=2.0, memory_limit=2.0):
    # A sudden spike in CPU/memory can mean a cryptomining attack
    return event.get("cpu", 0) > cpu_limit or event.get("memory", 0) > memory_limit


def is_bad_volume_mount(event):
    # Attackers may mount a host path to break out of the container
    for path in event.get("volume_mounts", []):
        if path in HOST_PATHS:
            return True
    return False


def is_untrusted_cronjob_change(event):
    # Attackers can abuse CronJobs to repeatedly run malware
    if not event.get("cronjob_change", False):
        return False
    return event.get("account") not in TRUSTED_CRONJOB_ACCOUNTS


def is_unusual_syscall(event):
    syscall = event.get("syscall")
    if syscall is None:
        return False
    return syscall not in ALLOWED_SYSCALLS


def too_many_failed_requests(recent_results, threshold=0.5):
    # recent_results is a list of True/False for an account's last N requests
    if len(recent_results) < 5:
        return False
    fail_rate = recent_results.count(False) / len(recent_results)
    return fail_rate >= threshold


def matches_any_rule(event):
    checks = [
        is_privileged_container(event),
        is_unknown_image(event),
        is_pod_ip_source(event),
        is_anonymous_account(event),
        is_resource_spike(event),
        is_bad_volume_mount(event),
        is_untrusted_cronjob_change(event),
        is_unusual_syscall(event),
    ]
    return any(checks)


if __name__ == '__main__':
    normal_event = {
        "pod_ip": "10.1.2.3",
        "image": "myorg/web:1.4",
        "image_digest": "sha256:abc123",
        "privileged": False,
        "run_as_root": False,
        "volume_mounts": ["/data"],
        "account": "jane",
        "account_type": "user",
        "source_ip": "192.168.1.5",
        "cpu": 0.41,
        "memory": 0.34,
        "cronjob_change": False,
        "syscall": "read",
    }

    attack_event = {
        "pod_ip": "10.1.2.3",
        "image": "myorg/web:1.4",
        "image_digest": "sha256:deadbeef",
        "privileged": True,
        "run_as_root": True,
        "volume_mounts": ["/"],
        "account": "system:anonymous",
        "account_type": "anonymous",
        "source_ip": "10.1.2.3",
        "cpu": 5.0,
        "memory": 4.8,
        "cronjob_change": True,
        "syscall": "ptrace",
    }

    print("Normal event matches a rule:", matches_any_rule(normal_event))
    print("Attack event matches a rule:", matches_any_rule(attack_event))
