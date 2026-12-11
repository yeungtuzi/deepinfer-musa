import subprocess, sys
x = subprocess.run([sys.executable, "-u", "notes/ipc_dual.py", "producer"], capture_output=True, text=True)
h = x.stdout.strip().splitlines()[-1]
y = subprocess.run("taskset -c 128 ".split() + [sys.executable, sys.argv[1], sys.argv[2], "consumer"], input=h + chr(10), capture_output=True, text=True, timeout=80)
print("PROD", x.stdout.strip()[:120])
print("OUT", y.stdout)
print("ERR", y.stderr[-500:])
print("RC", y.returncode)
