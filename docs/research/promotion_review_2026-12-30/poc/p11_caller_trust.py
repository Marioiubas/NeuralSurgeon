"""F12. The caller of verify_promotion chooses anchors, verifier and clock; promote() neither checks nor records them."""
from common import *
w = World(); c = w.cand(); mk = Key(w.tmp, "mine"); (w.tmp / "mykeyring").write_text(str(mk.pub))
mine = TrustAnchors(w.tmp / "mykeyring", {"owner": mk.pub}, frozenset({POLICY}))
d = w.decision(c, key=mk); r = w.request(c, d); row = w.dep.promote("prod", w.verify(c.id, w.files(d, r, w.attest(r, mk)), anchors=mine))
print("own keys, name 'owner': deployed", row["candidate"], "approver", row["approver"], "| log fields:", sorted(row))
d = w.decision(c, at=time.time() - 301 * 86400); r = w.request(c, d, now=time.time() - 300 * 86400); f = w.files(d, r, w.attest(r))
print("old papers, real clock:", refused(lambda: w.verify(c.id, f))[:110])
print("old papers, now=<then>:", refused(lambda: w.verify(c.id, f, now=time.time() - 300 * 86400)))
print("old papers, now=nan   :", refused(lambda: w.verify(c.id, f, now=float("nan"))))
