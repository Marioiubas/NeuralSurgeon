"""Do the suggested smallest fixes stop F1, F2 and F5? Applied from outside; the code under review is not changed."""
from common import *
import os, threading, tempfile
from neuralsurgeon.personalize import registry as R
def snapshot(w, cid, files, **kw):           # F1 + F2: read once, keep a private copy under an absolute, fixed name
    with tempfile.TemporaryDirectory() as t:
        out = [Path(t) / n for n in ("decision.json", "request.json", "attestation.json")]
        for src, dst in zip(files, out): dst.write_bytes(Path(src).read_bytes())
        return w.verify(cid, out, **kw)
w = World(); good, bad = w.cand(b"good", "good"), w.cand(b"bad", "bad"); old = w.genuine(good); gd, gr, ga = (p.read_bytes() for p in old)
fd = json.loads(gd) | {"subjects": [{"digest": bad.digest}]}; fr = w.request(bad, fd)
for order in ((gd, canonical(fd)), (canonical(fd), gd)):
    d = Path(tempfile.mkdtemp(dir=w.tmp)); os.mkfifo(d / "decision.json"); (d / "request.json").write_bytes(fr); (d / "att.json").write_bytes(ga)
    threading.Thread(target=lambda: (d / "decision.json").write_bytes(order[0]), daemon=True).start()
    print("F1 with one read:", refused(lambda: snapshot(w, bad.id, (d / "decision.json", d / "request.json", d / "att.json")))[:120])
d = Path(tempfile.mkdtemp(dir=w.tmp)); os.chdir(d); Path("--help").write_bytes(canonical(fd)); Path("-h").write_bytes(fr); Path("a").write_text("{}")
print("F2 with one read:", refused(lambda: snapshot(w, bad.id, (Path("--help"), Path("-h"), Path("a"))))[:120])
print("genuine chain still accepted:", snapshot(w, good.id, old).candidate_id == good.id)
R.canonical = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()   # F5: only for log rows in a real change
w.deploy(good, reason="ok\u2028\x85"); print("F5 with ASCII rows: log readable, current =", w.dep.current("prod"), "| reason kept:", w.dep.history("prod")[-1]["reason"] == "ok\u2028\x85")
