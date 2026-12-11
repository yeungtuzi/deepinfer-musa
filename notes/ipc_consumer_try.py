import sys, torch, torch_musa
tn = torch.zeros(4, device="musa:0")
print("consumer ready pid", __import__("os").getpid(), flush=True)
line = sys.stdin.readline().strip()
print("got line len", len(line), flush=True)
