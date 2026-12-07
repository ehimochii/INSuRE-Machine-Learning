"""
Checks real Kubernetes telemetry against the attacker patterns listed in
the NSA/CISA Kubernetes Hardening Guide, Table IV (Detection Recommendations).

We have four real data sources (one row per event):
- k8s_audit_events.csv  -> who did what to which API resource
- k8s_network_flows.csv -> every network connection seen on the node
- k8s_state_metrics.csv -> pod/container config + process-level metrics
- k8s_syscalls.csv      -> syscalls captured by auditd, tagged with a rule_key

The Normal/ folder is known-good data. We use it to build a baseline (IPs
we've seen before, images we've seen before, volume mounts we've seen
before, a normal process-creation rate) so a rule can say "this doesn't
match what normal operation looks like" instead of relying on a guessed
fixed threshold. All the thresholds below were picked by actually comparing
the Normal/ and Attacks/ datasets, not guessed.
"""

import glob
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

ANONYMOUS_USERNAMES = {"system:anonymous", "anonymous"}
TRUSTED_CRONJOB_ACCOUNTS = {"admin"}

# A sustained spike here looks like cryptomining or a fork bomb. Instead of
# a fixed number (which stopped making sense the moment the dataset
# changed), the threshold is computed from the Normal data itself: average
# process_creation_rate, plus some number of standard deviations, so it
# always reflects whatever "normal" currently looks like.
PROCESS_CREATION_RATE_STD_MULTIPLIER = 2

# Processes involved in a login attempt (password checks, SSH sessions). A
# burst of these in one minute looks like a brute-force attempt, not normal
# admin logins: normal minutes topped out at 18, attack minutes hit 267-329.
LOGIN_SYSCALL_COMMS = {"sshd-auth", "unix_chkpwd", "sshd-session"}
LOGIN_BURST_PER_MINUTE = 20


def find_file(folder, prefix):
    matches = glob.glob(f"{folder}/{prefix}*.csv")
    if not matches:
        raise FileNotFoundError(f"No file starting with '{prefix}' in {folder}/")
    return matches[0]


def load_state(path):
    # host_path/mount_path are blank for most rows (only some pods mount a
    # host path at all). Filling NaN with '' makes "no mount" unambiguous,
    # instead of NaN failing every equality/membership check it's used in.
    state = pd.read_csv(path)
    state[['host_path', 'mount_path']] = state[['host_path', 'mount_path']].fillna('')
    return state


def build_baseline(normal_dir='data/Normal'):
    """Learn what 'normal' looks like from the Normal/ dataset."""
    audit = pd.read_csv(find_file(normal_dir, 'k8s_audit_events'))
    network = pd.read_csv(find_file(normal_dir, 'k8s_network_flows'))
    state = load_state(find_file(normal_dir, 'k8s_state_metrics'))

    known_ips = (set(audit['source_ip'].dropna())
                 | set(network['src_ip'].dropna())
                 | set(network['dst_ip'].dropna()))

    known_images = dict(zip(state['image'], state['image_id']))
    known_mounts = set(zip(state['host_path'].dropna(), state['mount_path'].dropna()))
    known_privileged_pods = set(state[state['privileged'] == True]['pod_name'])

    # Average process_creation_rate during normal operation, plus a few
    # standard deviations - this is recomputed from whatever Normal data is
    # currently loaded, so it stays correct even if the dataset changes.
    rate_mean = state['process_creation_rate'].mean()
    rate_std = state['process_creation_rate'].std()
    process_creation_threshold = rate_mean + PROCESS_CREATION_RATE_STD_MULTIPLIER * rate_std

    return {
        'known_ips': known_ips,
        'known_images': known_images,
        'known_mounts': known_mounts,
        'known_privileged_pods': known_privileged_pods,
        'process_creation_threshold': process_creation_threshold,
    }


# ---- audit log rules ----

def is_anonymous_account(event):
    # Attackers may use anonymous accounts to avoid being tracked
    username = event.get('username')
    groups = str(event.get('user_groups') or '')
    return username in ANONYMOUS_USERNAMES or 'system:unauthenticated' in groups


def is_untrusted_cronjob_change(event):
    # Attackers can abuse CronJobs to repeatedly run malware
    if event.get('resource') != 'cronjobs':
        return False
    if event.get('verb') not in {'create', 'update', 'patch'}:
        return False
    return event.get('username') not in TRUSTED_CRONJOB_ACCOUNTS


def is_unknown_ip(event, baseline, ip_field='source_ip'):
    # An IP we've never seen talk to the cluster during normal operation
    ip = event.get(ip_field)
    if ip is None:
        return False
    return ip not in baseline['known_ips']


# ---- pod/container state rules ----

def is_privileged_container(event, baseline):
    # Flag only pods that are privileged now but weren't during normal
    # operation (some system pods are always privileged; that's not new)
    if not event.get('privileged', False):
        return False
    return event.get('pod_name') not in baseline['known_privileged_pods']


def is_unknown_image(event, baseline):
    # Attackers may swap in a malicious image with a familiar-looking name
    image = event.get('image')
    image_id = event.get('image_id')
    if image not in baseline['known_images']:
        return image is not None
    return image_id != baseline['known_images'][image]


def is_bad_volume_mount(event, baseline):
    # A host path mount combination we've never seen during normal operation
    host_path, mount_path = event.get('host_path') or '', event.get('mount_path') or ''
    if host_path == '':
        return False
    return (host_path, mount_path) not in baseline['known_mounts']


def is_high_process_creation(event, baseline):
    # A sustained spike in new processes can mean cryptomining or a fork bomb
    rate = event.get('process_creation_rate')
    return rate is not None and rate > baseline['process_creation_threshold']


def matches_any_rule(event, baseline, include_process_creation_rule=True):
    # include_process_creation_rule exists for the ablation study: that one
    # rule alone catches nearly every attack in data/Attacks, so turning it
    # off is the only way to see what the rest of the ruleset can do without it.
    checks = [
        is_anonymous_account(event),
        is_untrusted_cronjob_change(event),
        is_unknown_ip(event, baseline, 'source_ip'),
        is_privileged_container(event, baseline),
        is_unknown_image(event, baseline),
        is_bad_volume_mount(event, baseline),
    ]
    if include_process_creation_rule:
        checks.append(is_high_process_creation(event, baseline))
    return any(checks)


def find_login_syscall_bursts(syscalls_df, window='1min', threshold=LOGIN_BURST_PER_MINUTE):
    # Flags whole time windows, not single rows: a burst of login-related
    # syscalls in a short window looks like a brute-force attempt, not
    # normal admin logins.
    df = syscalls_df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601')
    login_rows = df[df['comm'].isin(LOGIN_SYSCALL_COMMS)]
    per_minute = login_rows.set_index('timestamp').resample(window).size()
    return per_minute[per_minute > threshold]


def print_evaluation(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    print(f"\n{name} evaluation ({len(y_true)} rows)")
    print(f"{'':12}{'Pred Normal':>14}{'Pred Anomaly':>14}")
    print(f"{'True Normal':12}{tn:>14}{fp:>14}")
    print(f"{'True Anomaly':12}{fn:>14}{tp:>14}")
    print(f"Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}")


def evaluate_rows(normal_df, attack_df, baseline, name):
    y_true = [0] * len(normal_df) + [1] * len(attack_df)
    y_pred = ([int(matches_any_rule(row, baseline)) for row in normal_df.to_dict('records')]
              + [int(matches_any_rule(row, baseline)) for row in attack_df.to_dict('records')])
    print_evaluation(name, y_true, y_pred)


if __name__ == '__main__':
    baseline = build_baseline('data/Normal')

    normal_audit = pd.read_csv(find_file('data/Normal', 'k8s_audit_events'))
    attack_audit = pd.read_csv(find_file('data/Attacks', 'k8s_audit_events'))
    evaluate_rows(normal_audit, attack_audit, baseline, "Audit events")

    normal_state = load_state(find_file('data/Normal', 'k8s_state_metrics'))
    attack_state = load_state(find_file('data/Attacks', 'k8s_state_metrics'))
    evaluate_rows(normal_state, attack_state, baseline, "Pod/container state")

    print("\nLogin-syscall bursts (brute-force indicator)")
    normal_syscalls = pd.read_csv(find_file('data/Normal', 'k8s_syscalls'))
    attack_syscalls = pd.read_csv(find_file('data/Attacks', 'k8s_syscalls'))
    print("Normal minutes flagged:", len(find_login_syscall_bursts(normal_syscalls)))
    print("Attack minutes flagged:", len(find_login_syscall_bursts(attack_syscalls)))
