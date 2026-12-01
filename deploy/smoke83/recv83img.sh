#!/bin/bash
# recv83img.sh — .83 image receiver (house socket pattern). Port 31416.
python3 - <<PYEOF | docker load
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", 31416))
s.listen(5)
print("LISTENING-31416", file=sys.stderr, flush=True)
c, _ = s.accept()
print("CONNECTED", file=sys.stderr, flush=True)
while True:
    d = c.recv(1 << 22)
    if not d:
        break
    sys.stdout.buffer.write(d)
PYEOF
echo RECV83-IMG-DONE rc=$?
