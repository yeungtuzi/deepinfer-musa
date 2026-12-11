import subprocess, sys
x = subprocess.run([sys.executable, "-u", "notes/ipc_dual.py", "producer"], capture_output=True, text=True)
h = x.stdout.strip().splitlines()[-1]
y = subprocess.run(["taskset", "-c", "128", sys.executable, "-u", "notes/ipc_dual.py", "consumer"], input=h + chr(10), capture_output=True, text=True, timeout=80)
print("OUT", y.stdout)
print("RC", y.returncode)
