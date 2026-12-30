"""Control: the stand-in accepts a genuine chain and refuses forgeries when nobody interferes."""
from common import *
w = World(); g, b = w.cand(b"good", "good"), w.cand(b"bad", "bad")
print("genuine:", w.deploy(g)["candidate"] == g.id)
mal = Key(w.tmp, "mal"); fd = w.decision(b, key=mal); r = w.request(b, fd)
print("forged decision, forged request:", refused(lambda: w.verify(b.id, w.files(fd, r, w.attest(r, mal)))))
d, gd = w.decision(b), w.genuine(g); r = w.request(b, d)
print("real decision, attestation of another request:", refused(lambda: w.verify(b.id, w.files(d, r, gd[2].read_bytes()))))
