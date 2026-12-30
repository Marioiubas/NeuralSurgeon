"""F14-F16. Smaller deviations from the contract and schema."""
from common import *
import stat
w = World(); c = w.cand(); d = w.decision(c); now = time.time()
def att(r, dec=d, **k): return refused(lambda: w.verify(c.id, w.files(dec, r, w.attest(r)), **k))[:120]
print("request not canonical (indented):", att(json.dumps(json.loads(w.request(c, d)), indent=2).encode()))
print("requested_at 4 min ahead        :", att(w.request(c, d, now=now + 240)))
print("expires_at == now               :", att(w.request(c, d, now=int(now) - 60, life=60), now=float(int(now))))
print("decided_at 4 min ahead          :", att(w.request(c, d2 := w.decision(c, at=now + 240)), d2))
print("reason ' ', nonce ''            :", att(w.request(c, d, reason=" ", nonce="")))
print("reason true, nonce null         :", att(w.request(c, d, reason=True, nonce=None)))
print("-- odd shapes: refused, but not with PromotionRefused")
print("request is a list               :", att(b"[]"))
def dec(**o):
    b = {k: v for k, v in d.items() if k not in ("signature", "decision_digest")} | o
    return b | {"decision_digest": sha(canonical(b)), "signature": {"sig": w.gate.sign(canonical(b))}}
for n, o in {"subjects is a text": {"subjects": "x"}, "policy is a text": {"policy": "x"}, "policy digest is a list": {"policy": {"digest": []}}}.items():
    x = dec(**o); r = canonical(json.loads(w.request(c, d)) | {"decision_digest": x["decision_digest"]}); print(f"{n:32}:", att(r, x))
print("deeply nested request           :", att(b'{"a":' * 200000 + b"1" + b"}" * 200000))
p = w.reg.root / "candidates" / "odd@0.json"; p.write_text("[]"); print("candidate file is a list        :", refused(lambda: w.verify("odd@0", w.genuine(c))))
print("missing tool                    :", refused(lambda: w.verify(c.id, w.genuine(c), verifier=CodeProofVerifier("/nonexistent/codeproof"))))
print("-- evidence binding: made up digests are recorded as checked")
eb = EvidenceBinding(c.digest, *["sha256:" + x * 64 for x in "123"], {"name": "s", "version": "1"}, POLICY, "Training-run\u200b")
print("evidence_binding_digest in log  :", w.dep.promote("prod", w.verify(c.id, w.genuine(c), evidence=eb))["evidence_binding_digest"] == eb.digest)
print("-- identity")
def ident(**g): return CandidateIdentity(**{**c.__dict__, "runtime": Runtime(**{**c.runtime.__dict__, "generation": {"max_new_tokens": 8, "do_sample": False} | g})}).problems()
print("do_sample 1 / 'yes' without seed:", ident(do_sample=1), ident(do_sample="yes"), "| max_new_tokens true:", ident(max_new_tokens=True), "| seed true:", ident(do_sample=True, seed=True))
print("weights_digest + newline        :", CandidateIdentity(**{**c.__dict__, "base": c.base | {"weights_digest": c.base["weights_digest"] + "\n"}}).problems())
print("stored base weights checked     : no; 'ab'*32 names nothing in the registry, yet checks say:", w.verify(c.id, w.genuine(c)).checks[0])
s = w.tmp / "slow"; s.write_text("#!/bin/sh\nsleep 600\n"); s.chmod(0o755)
import threading; t = threading.Thread(target=lambda: refused(lambda: w.verify(c.id, w.genuine(c), verifier=CodeProofVerifier(str(s)))), daemon=True); t.start(); t.join(5)
print("tool that does not answer       : still waiting after 5 s:", t.is_alive()); sys.stdout.flush()
import subprocess; subprocess.run(["pkill", "-P", str(os.getpid())]); t.join(5)
