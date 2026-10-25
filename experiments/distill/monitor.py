#!/usr/bin/env python3
"""Background monitor for CropGuard distillation agent.
Checks filesystem/git state every 15s and appends to monitor.log.
"""
import subprocess, time, os, hashlib

REPO = "/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final"
LOG = os.path.join(REPO, "experiments/distill/MONITOR_LOG.md")

LAST_GIT_HEAD = None
LAST_RUNLOG_HASH = None
LAST_RESULTS_SIG = None

def git_log_last():
    r = subprocess.run(["git", "-C", REPO, "log", "--oneline", "-3"], capture_output=True, text=True)
    return r.stdout.strip()

def git_status_short():
    r = subprocess.run(["git", "-C", REPO, "status", "--short"], capture_output=True, text=True)
    return r.stdout.strip()

def file_hash(path):
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()[:12]
    except Exception:
        return None

def dir_sig(path):
    try:
        files = sorted(os.listdir(path))
        return f"{len(files)} entries: {files[:5]}"
    except Exception:
        return "MISSING"

with open(LOG, "w") as f:
    f.write(f"# Monitor Log\nStarted: {time.strftime('%Y-%m-%d %H:%M:%S IST')}\n\n")

while True:
    ts = time.strftime("%H:%M:%S")
    gl = git_log_last()
    gs = git_status_short()
    runlog = file_hash(os.path.join(REPO, "experiments/distill/RUNLOG.md"))
    results = dir_sig(os.path.join(REPO, "experiments/distill/results"))

    changes = []
    if gl != LAST_GIT_HEAD:
        changes.append("GIT_LOG: " + gl.replace("\n", " | "))
        LAST_GIT_HEAD = gl
    if gs:
        changes.append("GIT_STATUS: " + gs.replace("\n", " | "))
    if runlog and runlog != LAST_RUNLOG_HASH:
        changes.append("RUNLOG.md updated (hash: " + runlog + ")")
        LAST_RUNLOG_HASH = runlog
    if results != LAST_RESULTS_SIG:
        changes.append("RESULTS DIR: " + results)
        LAST_RESULTS_SIG = results

    if changes:
        with open(LOG, "a") as f:
            f.write("\n[" + ts + "] " + " | ".join(changes) + "\n")

    time.sleep(15)
