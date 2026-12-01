#!/usr/bin/env python3
# send84data.py — .84 data sender: tar (mcore0182-src + both code trees)
# -> socket to .83:31415. ~80M, parallel to the image stream.
import socket, sys, subprocess

s = socket.socket()
s.connect(("10.100.1.83", 31415))
print("CONNECTED", file=sys.stderr, flush=True)
p = subprocess.Popen(["tar", "-C", "/data/v84work", "-cf", "-",
                      "mcore0182-src", "glm-mtp-lora", "glm-mtp-lora-v11a"],
                     stdout=subprocess.PIPE)
while True:
    b = p.stdout.read(1 << 22)
    if not b:
        break
    s.sendall(b)
p.wait()
s.close()
print("SEND-DATA-DONE rc=%d" % p.returncode, file=sys.stderr, flush=True)
