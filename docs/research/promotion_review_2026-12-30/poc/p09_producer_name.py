"""F9. 'The approver is not the producer' compares two texts; the producer writes one of them."""
from common import *
import unicodedata
def attempt(producer, approver):
    w = World(); w.anchors = TrustAnchors(w.anchors.keyring, {approver: w.owner.pub}, w.anchors.approved_policies)
    c = w.cand(producer=producer); return refused(lambda: w.dep.promote("prod", w.verify(c.id, w.genuine(c, approver=approver))))[:90]
print("same text:", attempt("Owner ", "owner"))
for label, p, a in [("other name chosen", "nightly-run-7", "owner"), ("zero-width space", "owner\u200b", "owner"),
                    ("NFD against NFC", unicodedata.normalize("NFD", "ren\u00e9"), "ren\u00e9"), ("Cyrillic o", "\u043ewner", "owner"),
                    ("e-mail form", "owner@example.org", "owner")]:
    print(f"{label:20}", attempt(p, a)[:60])
for a in ("ci", "github-actions", "agent-1", "claude", "service-account", "agent\u200b"): print(f"approver {a!r:18}", attempt("x", a)[:60])
