#!/usr/bin/env python3
"""
scripts/poll_students_status.py
Streams execution logs for both student kernels and extracts exact epoch/seed progress.
"""
import json
import time
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionLogsStreamRequest

def poll_kernel(slug, max_seconds=15):
    api = KaggleApi()
    api.authenticate()
    
    with api.build_kaggle_client() as kaggle:
        req = ApiGetKernelSessionLogsStreamRequest()
        req.user_name = "harshalnandeshwar"
        req.kernel_slug = slug
        
        resp = kaggle.kernels.kernels_api_client.get_kernel_session_logs_stream(req)
        
        events = []
        t0 = time.time()
        for line in resp.iter_lines():
            if line:
                raw = line.decode("utf-8", errors="replace")
                if raw.startswith("data: "):
                    try:
                        d = json.loads(raw[6:])
                        msg = d.get("data", "")
                        if any(k in msg for k in ["Starting Seed", "Epoch", "complete", "Saved", "Seed", "metrics.json", "Val Macro-F1"]):
                            events.append((d.get("time", 0), msg.strip()))
                    except Exception:
                        pass
            if time.time() - t0 > max_seconds:
                break
        return events

def main():
    for slug in ["cropguard-kd-student-baseline", "cropguard-kd-student"]:
        print(f"\n==========================================")
        print(f"SLUG: {slug}")
        print(f"==========================================")
        evs = poll_kernel(slug, max_seconds=12)
        print(f"Captured {len(evs)} relevant log entries.")
        # Print summary lines (Seed starts, completions, and last 5 epochs)
        seed_lines = [msg for t, msg in evs if "Starting Seed" in msg or "complete" in msg or "Saved" in msg]
        for l in seed_lines:
            print("  [MILESTONE]", l)
        print("  --- Latest 5 epoch lines ---")
        epoch_lines = [msg for t, msg in evs if "Epoch" in msg]
        for l in epoch_lines[-5:]:
            print("  [PROGRESS]", l)

if __name__ == "__main__":
    main()
