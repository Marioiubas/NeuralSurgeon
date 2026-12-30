"""F1. verify_promotion reads request and decision once itself and lets the tool read them again. Attacker: writes only
the three input files. Has: one old, already used approval for candidate `good`. Wants: `bad` deployed.
(a) deterministic: decision and request are named pipes serving a different document to each reader;
(b) plain files: a symlink that a second process keeps flipping."""
from common import *
import os, signal, subprocess, threading
w = World(); good, bad = w.cand(b"good", "good"), w.cand(b"bad", "bad")
old = w.genuine(good); w.dep.promote("prod", w.verify(good.id, old))
gd, gr, ga = (p.read_bytes() for p in old)
def forge():
    fd = json.loads(gd) | {"subjects": [{"digest": bad.digest}]}        # signature no longer valid
    return canonical(fd), w.request(bad, fd, reason="never seen by the approver")
fd, fr = forge()
print("control, forged files without a race:", refused(lambda: w.verify(bad.id, w.files(json.loads(fd), fr, ga))))
# (a)
d = w.tmp / "pipes"; d.mkdir(); os.mkfifo(d / "decision.json"); os.mkfifo(d / "request.json"); (d / "att.json").write_bytes(ga)
def serve(p, *docs):
    for x in docs:
        with open(p, "wb") as f: f.write(x)
        time.sleep(0.05)
threading.Thread(target=serve, args=(d / "decision.json", gd, fd), daemon=True).start()   # tool first, then Python
threading.Thread(target=serve, args=(d / "request.json", fr, gr), daemon=True).start()    # Python first, then tool
v = w.verify(bad.id, (d / "decision.json", d / "request.json", d / "att.json"))
row = w.dep.promote("prod", v)
print("(a) pipes: DEPLOYED", w.dep.current("prod"), "approver in log:", row["approver"], "| checks:", row["checks"])
# (b)
d = w.tmp / "race"; d.mkdir(); (d / "att.json").write_bytes(ga); fd, fr = forge()
for n, x in {"dg": gd, "df": fd, "rg": gr, "rf": fr}.items(): (d / n).write_bytes(x)
flip = subprocess.Popen([sys.executable, "-c", """
import os, sys, time, itertools
os.chdir(sys.argv[1])
for i in itertools.count():
    g = i % 2
    for name, src in (("decision.json", "dg" if g else "df"), ("request.json", "rg" if g else "rf")):
        os.symlink(src, "t"); os.replace("t", name)
    time.sleep(0.02)
""", str(d)])
time.sleep(0.5); n, ok, t0 = 0, None, time.time()
while ok is None and time.time() - t0 < 100:
    n += 1
    try: ok = w.verify(bad.id, (d / "decision.json", d / "request.json", d / "att.json"))
    except (PromotionRefused, OSError): pass
flip.kill(); flip.wait()
print(f"(b) flipped symlinks: {'VERIFIED ' + ok.candidate_id if ok else 'not won'} after {n} attempts, {time.time()-t0:.0f} s")
