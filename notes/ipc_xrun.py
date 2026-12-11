import subprocess, sys
p = subprocess.Popen([sys.executable, "-u", "notes/ipc_xproc.py", "prod"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
print(p.stdout.readline().strip()); hexs = p.stdout.readline().strip()
c = subprocess.run([sys.executable, "-u", "notes/ipc_xproc.py", "cons"], input=hexs + chr(10), capture_output=True, text=True, timeout=60)
p.stdin.write("x" + chr(10)); p.stdin.flush(); p.wait()
print(c.stdout.strip()); print(c.stderr[-300:])
