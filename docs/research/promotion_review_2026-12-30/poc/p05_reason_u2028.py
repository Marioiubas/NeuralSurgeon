"""F5. The log is written with ensure_ascii=False and read with str.splitlines(), which also splits at U+2028, U+2029,
U+0085. One such character in producer-supplied text (candidate name, request reason) makes the log unreadable for
every alias: no rollback, no promotion, no current()."""
from common import *
for where in ("candidate name", "request reason", "rollback reason"):
    w = World(); a, b = w.cand(b"a", "a"), w.cand(b"b", "b" + ("\u2028" if where == "candidate name" else ""))
    w.deploy(a); w.deploy(a, "other-alias")
    if where == "rollback reason": w.deploy(b); w.dep.rollback("prod", "owner", "bad output\u2028")
    else: w.deploy(b, reason="ok" + ("\x85" if where == "request reason" else ""))
    print(where, "| row was written, then:")
    for n, f in {"rollback(prod)": lambda: w.dep.rollback("prod", "owner", "r"), "rollback(other-alias)": lambda: w.dep.rollback("other-alias", "owner", "r"),
                 "current(other-alias)": lambda: w.dep.current("other-alias"), "promote": lambda: w.deploy(a)}.items(): print("   ", n, "->", refused(f)[:110])
