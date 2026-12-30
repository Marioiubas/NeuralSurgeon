"""F4. promote() does not check again what verify_promotion checked: expiry, revocation, digest."""
from common import *
w = World(); c = w.cand()
v = w.verify(c.id, w.genuine(c, life=8)); time.sleep(5)
dec = w.decision(c); r = w.request(c, dec, life=2, now=time.time() - 3)
print("request expired, verify now:", refused(lambda: w.verify(c.id, w.files(dec, r, w.attest(r)))))
print("promote with the object verified before expiry:", w.dep.promote("prod", v)["candidate"])
v = w.verify(c.id, w.genuine(c)); rv = w.tmp / "revoked"; rv.write_text(str(w.gate.pub))
an = TrustAnchors(w.anchors.keyring, {}, frozenset(), revoked=rv)
print("all trust withdrawn, verify now:", refused(lambda: w.verify(c.id, w.genuine(c), anchors=an)))
print("promote with the object verified before:", w.dep.promote("prod", v)["candidate"])
w2 = World(); c2 = w2.cand()
print("same object, another registry:", w2.dep.promote("prod", w.verify(c.id, w.genuine(c)))["candidate"] == c2.id)
