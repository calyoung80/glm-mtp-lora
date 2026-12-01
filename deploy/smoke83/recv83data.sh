#!/bin/bash
# recv83data.sh — .83 data receiver (house socket pattern). Port 31415,
# tar-extract to /data/v83work.
mkdir -p /data/v83work
python3 - <<PYEOF | tar xf - -C /data/v83work
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", 31415))
s.listen(5)
print("LISTENING-31415", file=sys.stderr, flush=True)
c, _ = s.accept()
print("CONNECTED", file=sys.stderr, flush=True)
while True:
    d = c.recv(1 << 22)
    if not d:
        break
    sys.stdout.buffer.write(d)
PYEOF
echo RECV83-DATA-DONE rc=$?
