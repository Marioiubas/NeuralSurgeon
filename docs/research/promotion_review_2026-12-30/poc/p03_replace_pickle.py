"""F3. A VerifiedPromotion is not only made by verify_promotion: dataclasses.replace keeps the token, and pickle
skips __post_init__. Also: it carries no expiry and no registry, so it can be used later or elsewhere."""
from common import *
import dataclasses, pickle, copy
w = World(); good, bad = w.cand(b"good", "good"), w.cand(b"bad", "bad")
v = w.verify(good.id, w.genuine(good)); w.dep.promote("prod", v)
x = dataclasses.replace(v, candidate_id=bad.id, candidate_digest=bad.digest, request_digest="sha256:" + "0" * 64)
print("replace(): DEPLOYED", w.dep.promote("prod", x)["candidate"], "approver", x.approver)
y = dataclasses.replace(v, alias="payments", request_digest="made up")
print("replace(alias=...): DEPLOYED to", w.dep.promote("payments", y)["alias"])
z = pickle.loads(pickle.dumps(v).replace(good.id.encode(), good.id.encode()).replace(v.request_digest.encode(), b"sha256:" + b"1" * 64))
print("edited pickle:", type(z).__name__, "token valid:", z._token is v._token, "DEPLOYED", w.dep.promote("prod", z)["candidate"])
print("direct construction:", refused(lambda: VerifiedPromotion(**{**v.__dict__, "_token": None})))
