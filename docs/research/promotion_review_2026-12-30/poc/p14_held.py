"""Attacks that did not work."""
from common import *
import subprocess, signal
w = World(); a, b = w.cand(b"a", "a"), w.cand(b"b", "b"); f = w.genuine(a); v = w.verify(a.id, f); w.dep.promote("prod", v)
S = lambda n, g: print(f"{n:58}", refused(g)[:150])
S("same request again (promote)", lambda: w.dep.promote("prod", w.verify(a.id, f)))
S("same request again (used_requests given)", lambda: w.verify(a.id, f, used_requests=w.dep.used_requests))
w.dep.rollback("prod", "o", "r"); S("same request again after a rollback", lambda: w.dep.promote("prod", w.verify(a.id, f)))
S("request for prod used for another alias", lambda: w.verify(a.id, w.genuine(a), alias="payments"))
S("VerifiedPromotion for prod given to another alias", lambda: w.dep.promote("payments", w.verify(a.id, w.genuine(a))))
d = w.decision(a); r = w.request(a, d); att = w.attest(r)
S("whitespace added to a signed request", lambda: w.verify(a.id, w.files(d, r + b"\n", att)))
S("request of a with candidate b", lambda: w.verify(b.id, w.files(d, r, att)))
r2 = r.replace(b'"alias":"prod"', b'"alias":"prod","alias":"prod"'); S("duplicate key in request", lambda: w.verify(a.id, w.files(d, r2, w.attest(r2))))
r2 = r.replace(b'"reason":"ok"', b'"reason":NaN'); S("NaN in request", lambda: w.verify(a.id, w.files(d, r2, w.attest(r2))))
fs = w.files(d, r, att); fs[0].write_bytes(canonical(d)[:-1] + b',"outcome":"accept"}'); S("duplicate key in decision", lambda: w.verify(a.id, fs))
mal = Key(w.tmp, "m"); S("attestation with another key", lambda: w.verify(a.id, w.files(d, r, w.attest(r, mal))))
x = json.dumps({"purpose": "human-labels", "sig": w.owner.sign(b"human-labels\0" + r)}).encode(); S("attestation for another purpose", lambda: w.verify(a.id, w.files(d, r, x)))
dd = w.decision(a, "block"); r2 = w.request(a, dd); S("signed BLOCK", lambda: w.verify(a.id, w.files(dd, r2, w.attest(r2))))
dd = w.decision(a, at=time.time() - 31 * 86400); r2 = w.request(a, dd); S("decision 31 days old", lambda: w.verify(a.id, w.files(dd, r2, w.attest(r2))))
r2 = w.request(a, d, now=time.time() + 400); S("requested_at 400 s ahead", lambda: w.verify(a.id, w.files(d, r2, w.attest(r2))))
r2 = w.request(a, d, life=8 * 86400); S("lifetime 8 days", lambda: w.verify(a.id, w.files(d, r2, w.attest(r2))))
r2 = canonical(json.loads(r) | {"expires_at": "2099-01-01T00:00:00"}); S("expiry without time zone", lambda: w.verify(a.id, w.files(d, r2, w.attest(r2))))
r2 = w.request(a, d, approver="Agent "); S("approver 'Agent '", lambda: w.verify(a.id, w.files(d, r2, w.attest(r2))))
k = w.tmp / "killed"; k.write_text("#!/bin/sh\nkill -9 $$\n"); k.chmod(0o755); S("tool killed by a signal", lambda: w.verify(a.id, w.files(d, r, att), verifier=CodeProofVerifier(str(k))))
p = w.reg.artifact_path(b.operations[0].artifacts["vector"]); v = w.verify(b.id, w.genuine(b)); w.deploy(b); old = p.read_bytes(); p.write_bytes(b"altered")
S("artifact altered between verify and promote", lambda: w.dep.promote("prod", v)); w.deploy(a); S("rollback to a candidate with an altered artifact", lambda: w.dep.rollback("prod", "o", "r"))
p.write_bytes(old); m = w.reg.candidate_path(b.id); m.write_bytes(m.read_bytes().replace(b"training-run", b"training-ru_")); S("rollback to a candidate with an altered manifest", lambda: w.dep.rollback("prod", "o", "r"))
S("artifact digest with ../", lambda: w.reg.add_candidate(CandidateIdentity(**{**a.__dict__, "operations": (Operation("steering", {"vector": "sha256:../../x"}),)})))
# separate processes, one request
w = World(); a = w.cand(b"a", "a"); f = w.genuine(a)
child = f"""import sys; sys.path.insert(0, {str(HERE)!r}); from common import *
r = Registry({str(w.reg.root)!r}); an = TrustAnchors(Path({str(w.anchors.keyring)!r}), {{"owner": Path({str(w.owner.pub)!r})}}, frozenset({{POLICY}}))
v = verify_promotion(registry=r, alias="prod", candidate_id={a.id!r}, decision_path=Path({str(f[0])!r}), request_path=Path({str(f[1])!r}), attestation_path=Path({str(f[2])!r}), anchors=an, verifier=CodeProofVerifier(BIN))
print("ready", flush=True); sys.stdin.readline(); print(refused(lambda: Deployments(r).promote("prod", v))[:60])"""
ps = [subprocess.Popen([sys.executable, "-c", child], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(8)]
[q.stdout.readline() for q in ps]; [(q.stdin.write("\n"), q.stdin.flush()) for q in ps]; out = [q.communicate()[0].strip() for q in ps]
print("8 processes, one request: accepted", out.count("ACCEPTED"), "| rows", len(w.dep.history("prod")))
