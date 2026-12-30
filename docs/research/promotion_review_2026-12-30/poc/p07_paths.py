"""F7. The candidate name is used as a file name without any check, and the name is the producer's.
Effect: add_candidate writes outside the registry, and a deployed candidate's manifest can live in the producer's folder."""
from common import *
w = World(); home = w.tmp / "producer-home"; home.mkdir()
for name in ("../../escaped", str(home / "cand")):
    c = w.cand(b"x", name); p = w.reg.candidate_path(c.id)
    print(repr(name[-24:]), "-> problems():", c.problems(), "| written inside registry:", p.resolve().is_relative_to(w.reg.root.resolve()), "| exists:", p.exists())
print("promoted:", w.deploy(c)["candidate"] == c.id, "| file read by the registry is in the producer's folder:", w.reg.candidate_path(w.dep.current("prod")).parent == home)
b = w.cand(b"b", "b"); w.deploy(b); w.reg.candidate_path(c.id).unlink()
print("producer deletes own file, rollback to it:", refused(lambda: w.dep.rollback("prod", "owner", "r"))[:90])
print("candidates listed inside the registry:", [x.name for x in (w.reg.root / "candidates").iterdir()])
# the producer can also place the file directly: nobody has to call add_candidate
c = w.cand(b"y", str(home / "direct")); data = c.manifest_bytes(); w.reg.candidate_path(c.id).unlink(); (home / f"{c.id.split('/')[-1]}.json").write_bytes(data)
print("manifest never registered, only lying in the producer's folder: deployed:", w.deploy(c)["candidate"] == c.id)
