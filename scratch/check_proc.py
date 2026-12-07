import psutil
for p in psutil.process_iter(['pid', 'name', 'cmdline', 'cpu_percent', 'memory_info']):
    try:
        cmd = " ".join(p.info['cmdline'] or [])
        if 'app_rvc.py' in cmd:
            print(f"PID: {p.info['pid']}, CPU: {p.info['cpu_percent']}%, Mem: {p.info['memory_info'].rss / 1024 / 1024:.1f}MB, Cmd: {cmd[:60]}")
    except Exception:
        pass
