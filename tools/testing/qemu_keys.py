#!/usr/bin/env python3
"""Drives PocketAI in QEMU like a person at a keyboard: boots an image, waits for text on the serial console, sends real key scancodes
through the QEMU monitor (sendkey) and saves screenshots (screendump -> PNG).
Usage: qemu_keys.py image.img script.txt outdir [--mem 1024] [--accel whpx]
script lines:  wait <text> [timeout_s] | type <ascii text> | key <qemu key name> | shot <name> | sleep <s> | quit
The serial log (UTF-8 as printed by PocketAI) is written to outdir/serial.log."""
import sys, os, socket, subprocess, time, threading, argparse
ap = argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("script"); ap.add_argument("out"); ap.add_argument("--mem", default="1024"); ap.add_argument("--accel", default="")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); Q = r"C:\Program Files\qemu"
vars_ = os.path.join(R, "build", "OVMF_VARS.fd")
if os.path.exists(vars_): os.remove(vars_)
import shutil; shutil.copy(os.path.join(Q, "share", "edk2-i386-vars.fd"), vars_)
cpu = "host,-vmx,-smx,-lmce" if a.accel else "max"
cmd = [os.path.join(Q, "qemu-system-x86_64.exe"), "-machine", "q35", "-m", a.mem, "-cpu", cpu, "-drive", "if=pflash,format=raw,unit=0,readonly=on,file=" + os.path.join(Q, "share", "edk2-x86_64-code.fd"),
       "-drive", "if=pflash,format=raw,unit=1,file=" + vars_, "-net", "none", "-drive", "format=raw,if=none,id=usb0,snapshot=on,file=" + a.image, "-device", "qemu-xhci", "-device", "usb-storage,drive=usb0",
       "-display", "none", "-serial", "tcp:127.0.0.1:4455,server,nowait", "-monitor", "tcp:127.0.0.1:4456,server,nowait"]
if a.accel: cmd += ["-accel", a.accel]
p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
def conn(port):
    for _ in range(100):
        try: return socket.create_connection(("127.0.0.1", port), timeout=2)
        except OSError: time.sleep(0.2)
    raise SystemExit("cannot connect to QEMU port %d" % port)
ser, mon = conn(4455), conn(4456); buf = bytearray(); lock = threading.Lock()
def pump():
    while True:
        try: d = ser.recv(4096)
        except OSError: break
        if not d: break
        with lock: buf.extend(d)
threading.Thread(target=pump, daemon=True).start()
def monitor(c):
    mon.sendall((c + "\n").encode()); time.sleep(0.15)
    try: mon.settimeout(0.3); mon.recv(65536)
    except Exception: pass
KEYS = {" ": "spc", ".": "dot", ",": "comma", "/": "slash", "-": "minus", "?": "shift-slash", "!": "shift-1"}
def sendkey(k): monitor("sendkey " + k); time.sleep(0.12)
def text(t): return bytes(buf).decode("utf8", "replace")
for line in open(a.script, encoding="utf8").read().split("\n"):
    line = line.rstrip("\r")
    if not line or line.startswith("#"): continue
    op, _, arg = line.partition(" ")
    if op == "wait":
        want, _, to = arg.rpartition(" ") if arg.rsplit(" ", 1)[-1].isdigit() else (arg, "", "120")
        end = time.time() + float(to or 120)
        while want not in text(""):
            if time.time() > end or p.poll() is not None: print("TIMEOUT waiting for", repr(want)); break
            time.sleep(0.3)
        else: print("saw", repr(want))
    elif op == "type":
        for ch in arg: sendkey(("shift-" + ch.lower()) if ch.isupper() else KEYS.get(ch, ch))
    elif op == "key": sendkey(arg)
    elif op == "sleep": time.sleep(float(arg))
    elif op == "shot":
        ppm = os.path.abspath(os.path.join(a.out, arg + ".ppm")); monitor("screendump " + ppm.replace("\\", "/")); time.sleep(0.8)
        try:
            from PIL import Image; Image.open(ppm).save(os.path.join(a.out, arg + ".png")); print("shot", arg)
        except Exception as e: print("shot failed", e)
    elif op == "quit": break
open(os.path.join(a.out, "serial.log"), "wb").write(bytes(buf)); monitor("quit"); p.wait(timeout=20)
