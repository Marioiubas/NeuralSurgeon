"""F10/F11. Rollback takes the approver as free text, checks nothing about trust, and cannot get past a damaged predecessor."""
from common import *
w = World(); a, b, c = (w.cand(x.encode(), x) for x in "abc")
w.deploy(a); w.deploy(b)
row = w.dep.rollback("prod", "owner", "")
print("anyone, no key, empty reason -> now deployed:", row["candidate"] == a.id, "| log says approver:", row["approver"], "| fields:", sorted(row))
w.deploy(b); print("approver 'agent':", w.dep.rollback("prod", "agent", "auto")["approver"], "| approver '':", refused(lambda: w.dep.rollback("prod", "", "")))
w = World(); a, b, c = (w.cand(x.encode(), x) for x in "abc"); w.deploy(a); w.deploy(b)
rv = w.tmp / "revoked"; rv.write_text(str(w.gate.pub)); an = TrustAnchors(w.anchors.keyring, {}, frozenset(), revoked=rv)
print("a under withdrawn trust, promote:", refused(lambda: w.verify(a.id, w.genuine(a), anchors=an))[:120])
print("a under withdrawn trust, rollback:", w.dep.rollback("prod", "owner", "r")["candidate"] == a.id)
w = World(); a, b, c = (w.cand(x.encode(), x) for x in "abc"); [w.deploy(x) for x in (a, b, c)]
w.reg.artifact_path(b.operations[0].artifacts["vector"]).unlink()
print("b's artifact is gone; rollback of c:", refused(lambda: w.dep.rollback("prod", "o", "r"))[:80], "| again:", refused(lambda: w.dep.rollback("prod", "o", "r"))[:40], "| still deployed:", w.dep.current("prod"))
