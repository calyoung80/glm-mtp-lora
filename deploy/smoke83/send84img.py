#!/usr/bin/env python3
# send84img.py — .84 image sender: docker save glm53-train-priv:snap ->
# socket to .83:31416 (the .92-authoritative e19d5002c713 copy).
import socket, sys, subprocess

s = socket.socket()
s.connect(("10.100.1.83", 31416))
print("CONNECTED", file=sys.stderr, flush=True)
p = subprocess.Popen(["docker", "save", "glm53-train-priv:snap"],
                     stdout=subprocess.PIPE)
while True:
    b = p.stdout.read(1 << 22)
    if not b:
        break
    s.sendall(b)
p.wait()
s.close()
print("SEND-IMG-DONE rc=%d" % p.returncode, file=sys.stderr, flush=True)
