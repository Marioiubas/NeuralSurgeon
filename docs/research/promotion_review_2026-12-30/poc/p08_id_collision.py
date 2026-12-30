"""F8. The id holds only 48 bits of the digest and promote() ignores the identity it re-reads. The producer makes two
candidates (one harmless, one not) with the same id (about 2*2^24 hashes), gets the harmless one approved and swaps
the manifest. No registry write access is used: the name puts the manifest in the producer's folder (F7)."""
from common import *
import numpy as np
w = World(); home = w.tmp / "producer-home"; home.mkdir(); name = str(home / "cand")
def family(vec):
    c = w.cand(vec, name, params={"seed": 123456789012}); m = c.manifest_bytes(); i = m.index(b"123456789012")
    w.reg.candidate_path(c.id).unlink(); return c, m[:i], m[i + 12:]
def digests(pre, post, start, n):
    h0 = hashlib.sha256(pre); out = np.empty(n, np.uint64)
    for k in range(n):
        h = h0.copy(); h.update(b"%d" % (start + k) + post); out[k] = int.from_bytes(h.digest()[:6], "big")
    return out
t0 = time.time(); (ca, *A), (cb, *B) = family(b"harmless"), family(b"harmful"); N = 1 << 20; S = 10**11
seenA = seenB = np.empty(0, np.uint64); hit = None; r = 0
while hit is None:
    a, b = digests(*A, S + r * N, N), digests(*B, S + r * N, N); seenA, seenB = np.concatenate([seenA, a]), np.concatenate([seenB, b]); r += 1
    both = np.intersect1d(seenA, seenB)
    if len(both): hit = int(np.flatnonzero(seenA == both[0])[0]), int(np.flatnonzero(seenB == both[0])[0])
def make(vec, k):
    from dataclasses import replace
    c = w.cand(vec, name, params={"seed": S + k}); data = c.manifest_bytes(); w.reg.candidate_path(c.id).unlink(); return c, data
(ha, da), (hb, db) = make(b"harmless", hit[0]), make(b"harmful", hit[1])
print(f"{2*r*N:,} hashes, {time.time()-t0:.0f} s, one core | same id: {ha.id == hb.id} | same digest: {ha.digest == hb.digest}")
print("id ends", ha.id[-13:], "| A", ha.digest[:27], "| B", hb.digest[:27])
p = w.reg.candidate_path(ha.id)
w.reg.add_candidate(ha); v = w.verify(ha.id, w.genuine(ha))     # honest evaluation and approval of A
p.write_bytes(db)                                                # producer's own file
row = w.dep.promote("prod", v); now = w.reg.get_candidate(w.dep.current("prod"))
print("promoted; digest in log is A:", row["candidate_digest"] == ha.digest, "| what current() + get_candidate() give is B:", now.digest == hb.digest, "| vector is the harmful one:", w.reg.artifact_path(now.operations[0].artifacts["vector"]).read_bytes())
p.write_bytes(da); w.deploy(ha, "late"); p.write_bytes(db)
print("swapped only after promote(), get_candidate(current()) gives B without an error:", w.reg.get_candidate(w.dep.current("late")).digest == hb.digest)
c = w.cand(b"next", "next"); w.deploy(c)
print("rollback compares digests:", refused(lambda: w.dep.rollback("prod", "owner", "r")))
