"""Shared set-up for the proofs: a registry, real Ed25519 keys and the stand-in tool in fakebin/."""
import base64, hashlib, json, os, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "repo"
sys.path.insert(0, str(REPO)); sys.dont_write_bytecode = True
import neuralsurgeon
assert Path(neuralsurgeon.__file__).is_relative_to(REPO), neuralsurgeon.__file__
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from neuralsurgeon.personalize import (CandidateIdentity, Deployments, EvidenceBinding, Operation, PromotionRefused,
    Registry, Runtime, TrustAnchors, VerifiedPromotion, verify_promotion)
from neuralsurgeon.personalize.promotion import PURPOSE, CodeProofVerifier, make_request
from neuralsurgeon.personalize.registry import canonical, strict_load

BIN = str(HERE / "fakebin" / "codeproof")
POLICY = "sha256:" + "70" * 32
def iso(t): return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def sha(b): return "sha256:" + hashlib.sha256(b).hexdigest()

class Key:
    def __init__(self, d, name):
        self.k = Ed25519PrivateKey.generate(); self.pub = d / f"{name}.pub.pem"
        self.pub.write_bytes(self.k.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
    def sign(self, b): return base64.b64encode(self.k.sign(b)).decode()

class World:
    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ns-poc-")); self.reg = Registry(self.tmp / "reg")
        self.dep = Deployments(self.reg)
        self.gate, self.owner = Key(self.tmp, "gate"), Key(self.tmp, "owner")     # private halves: evaluator, approver
        (self.tmp / "keyring").write_text(str(self.gate.pub))
        self.anchors = TrustAnchors(self.tmp / "keyring", {"owner": self.owner.pub}, frozenset({POLICY}))
        self.verifier = CodeProofVerifier(BIN); self.n = 0
    def art(self, b):
        f = self.tmp / "art.bin"; f.write_bytes(b); return self.reg.add_artifact(f)
    def cand(self, vec=b"good", name="cand", producer="training-run", params=None, **kw):
        c = CandidateIdentity(name=name, base={"model": "m", "revision": "r", "weights_digest": "sha256:" + "ab" * 32,
              "tokenizer_digest": "sha256:" + "cd" * 32},
            operations=(Operation("steering", {"vector": self.art(vec)}, params or {}),),
            runtime=Runtime({"torch": "2", "transformers": "5"}, "float32", "cpu", self.art(b"chat"),
                            {"max_new_tokens": 8, "do_sample": False}), producer=producer, **kw)
        self.reg.add_candidate(c); return c
    def decision(self, c, outcome="accept", key=None, at=None):
        """Only the evaluator can call this with the real gate key."""
        b = {"outcome": outcome, "decided_at": iso(at or time.time() - 60), "policy": {"digest": POLICY},
             "subjects": [{"digest": c.digest}], "evidence": [{"path": "r.json", "digest": "sha256:" + "aa" * 32,
             "integrity": "signed"}]}
        return b | {"decision_digest": sha(canonical(b)), "signature": {"sig": (key or self.gate).sign(canonical(b))}}
    def request(self, c, dec, alias="prod", approver="owner", reason="ok", life=3600, now=None, **over):
        self.n += 1
        r = strict_load(make_request(alias=alias, candidate=c, decision=dec, approver=approver, reason=reason,
                        lifetime_s=life, nonce=f"n{self.n}", now=now or time.time() - 5).decode())
        return canonical(r | over)
    def attest(self, data, key=None):
        """Only the approver can call this with the owner key."""
        return json.dumps({"purpose": PURPOSE, "sig": (key or self.owner).sign(PURPOSE.encode() + b"\0" + data)}).encode()
    def files(self, dec, req, att, d=None):
        d = Path(d or tempfile.mkdtemp(prefix="in-", dir=self.tmp)); out = d / "decision.json", d / "request.json", d / "att.json"
        for p, x in zip(out, (canonical(dec), req, att)): p.write_bytes(x)
        return out
    def verify(self, cid, files, alias="prod", **kw):
        kw = {"anchors": self.anchors, "verifier": self.verifier, "registry": self.reg} | kw
        return verify_promotion(alias=alias, candidate_id=cid, decision_path=files[0], request_path=files[1],
                                attestation_path=files[2], **kw)
    def genuine(self, c, alias="prod", **kw):
        d = self.decision(c); r = self.request(c, d, alias, **kw); return self.files(d, r, self.attest(r))
    def deploy(self, c, alias="prod", **kw): return self.dep.promote(alias, self.verify(c.id, self.genuine(c, alias, **kw), alias))

def refused(f):
    try: f(); return "ACCEPTED"
    except Exception as e: return f"{type(e).__name__}: {str(e)[:230]}"
