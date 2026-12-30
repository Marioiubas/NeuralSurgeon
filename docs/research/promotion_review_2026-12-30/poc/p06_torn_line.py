"""F6. An interrupted append leaves part of a line; every later call then fails for every alias.
A file size limit makes the real write stop half way (like a full disk)."""
from common import *
import resource, signal
w = World(); a = w.cand(b"a", "a"); w.deploy(a); w.deploy(a, "other"); v = w.verify(a.id, w.genuine(a))
size = w.dep.log.stat().st_size; signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (size + 200, resource.RLIM_INFINITY))
msg = refused(lambda: w.dep.promote("prod", v))
resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
print("promote during a full disk:", msg)
print("bytes added:", w.dep.log.stat().st_size - size)
for n, f in {"rollback(prod)": lambda: w.dep.rollback("prod", "o", "r"), "current(other)": lambda: w.dep.current("other"), "promote again": lambda: w.dep.promote("prod", v)}.items(): print(n, "->", refused(f)[:110])
w = World(); a = w.cand(b"a", "a"); w.deploy(a); w.dep.log.write_text(w.dep.log.read_text()[:-1])
print("only the final newline lost: current =", w.dep.current("prod"), "; next promote accepted:", bool(w.deploy(a)), "; then:", refused(lambda: w.dep.current("prod"))[:90])
