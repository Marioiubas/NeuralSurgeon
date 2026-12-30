"""F13. Needs write access to the registry folder (threat 3). The log has no signature, chain or outside copy."""
from common import *
import fcntl, threading
w = World(); a, b = w.cand(b"a", "a"), w.cand(b"b", "b"); v = w.verify(a.id, w.genuine(a)); w.dep.promote("prod", v)
with w.dep.log.open("a") as f: f.write('{"action":"promote","alias":"prod","candidate":"never-approved"}\n')
print("appended row -> current():", w.dep.current("prod"))
w.dep.log.write_text('{"action":"promote","alias":"prod","candidate":"%s","candidate_digest":"%s"}\n' % (b.id, b.digest) + w.dep.log.read_text().splitlines()[0] + "\n")
print("inserted earlier row -> rollback restores never approved b:", w.dep.rollback("prod", "o", "r")["candidate"] == b.id)
w.dep.log.unlink(); print("log deleted -> history:", w.dep.history("prod"), "| used request accepted again:", w.dep.promote("prod", v)["candidate"] == a.id)
w = World(); a = w.cand(b"a", "a"); w.deploy(a)
with w.dep._locked():
    (w.reg.root / "deployments.lock").unlink(); print("lock file deleted while held -> second holder gets in:", refused(lambda: w.deploy(a)))
with open(w.reg.root / "deployments.lock", "rb") as f:                    # read access is enough
    fcntl.flock(f, fcntl.LOCK_EX); t = threading.Thread(target=lambda: w.dep.rollback("prod", "o", "r"), daemon=True); t.start(); t.join(3)
    print("lock held through a read-only handle -> rollback still waiting after 3 s:", t.is_alive())
