"""Verify the preprint and interactive examples from saved arrays without a model run.

This command imports no deep-learning framework, makes no network requests,
and writes no results. To recheck the actual proofs use formal/verify.py.
"""
from pathlib import Path
import hashlib
import json
import sys
import zipfile

import numpy as np

from audit_operating_zones import produce
import audit_persistence
import readout_margin
import coded_certificate
import drive_certificate
import refresh_certificate
import motion_certificate
import window_certificate
from build_references import documents
from build_proofs import TOPICS,extract
from constant_targets import assets
from paper_content import Measurements,base_article

ROOT=Path(__file__).resolve().parents[1]


def ensure(ok,where):
    if not ok:
        raise ValueError(where)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(path):
    return json.loads((ROOT/path).read_bytes())


def assignment(name,location):
    row=(ROOT/location).read_text(encoding="utf8").strip()
    left="window."+name+"="
    ensure(row.startswith(left) and row.endswith(";"),location)
    return json.loads(row[len(left):-1])


def validate_trace():
    t=assignment("lstTrace","viewer/data/geometry/lst_trace.js")
    source=ROOT/"results/illustrations"
    shape=dict(frame=(32,64,3),direct=(32,64,3),attn=(6,3,36,36),tokens=(7,36,48),
               components=(3,32,48),temporal=(2,4,4),reduced=(32,8))
    with np.load(source/"lst_state.npz",allow_pickle=False) as archive:
        ensure(set(archive.files)==set(t),"Trace keys")
        saved={k:archive[k] for k in archive.files if k!="meta"}
        ensure(json.loads(str(archive["meta"]))==t["meta"],"Trace metadata")
    for key,value in saved.items():
        ensure(np.isfinite(value).all(),"Nonfinite "+key)
        ensure(np.array_equal(np.round(value.astype("float64"),7),t[key]),"Displayed "+key)
        if key in shape:
            ensure(value.shape==shape[key],"Shape "+key)
    for key in ("attn","temporal"):
        a=saved[key]
        ensure(np.min(a)>=0 and np.max(a)<=1,key+" probability range")
        np.testing.assert_allclose(a.sum(-1),1.,rtol=0,atol=2.e-6)
    np.testing.assert_allclose(saved["components"].sum(0),saved["tokens"][0,:32],rtol=0,atol=2.e-6)
    b=saved["h_bu"][-1].astype(float)
    prev=saved["h_src"][-2].astype(float)
    delayed=saved["alpha"]*prev*(np.linalg.norm(b)/(np.linalg.norm(prev)+1.e-5))
    current=saved["beta"]*b
    raw=current+delayed
    for key,value in (("current",current),("delayed",delayed),
                      ("h_dest",raw*np.linalg.norm(b)/(np.linalg.norm(raw)+1.e-5))):
        observed=saved[key][-1] if key=="h_dest" else saved[key]
        np.testing.assert_allclose(observed,value,rtol=4.e-6,atol=2.e-6)
    m=t["meta"]
    with np.load(source/"prefix.npz",allow_pickle=False) as a:
        meta=json.loads(str(a["metadata"]))
        ensure(all(m[k]==v for k,v in meta.items()),"Prefix provenance")
        ensure(a["detector"].shape[0]==m["frame"]+1==m["steps"],"Window length")
        np.testing.assert_array_equal(a["detector"][-1],saved["frame"])
        native=a["output"][-1,-32*64*3:].reshape(32,64,3)
        ensure(float(np.max(np.abs(saved["direct"]-native)))<=m["max_error"]<=2.e-4,
               "The original next-frame values disagree")
    weights=ROOT/"results/video/p1/101/full/model.pt"
    ensure(digest(weights)==m["weights_sha256"],"Weights digest")
    print("Figures 1 and 2 · patch sum, attention, delayed return, both normalizations and forecast")


def main():
    record=load("results/paper.json")
    for name,expected in record["sources"].items():
        path=(ROOT/name).resolve()
        ensure(path.is_relative_to(ROOT) and digest(path)==expected,"Source "+name)
    a=Measurements()
    pages=base_article(a)
    ensure(len(a.references)==record["references"],"Citations")
    ensure(len(pages)==8 and len(a.completed)==len(record["conditions"]),"Sections or arms")
    for name,text in documents(a.references).items():
        ensure((ROOT/"docs"/name).read_text(encoding="utf8")==text,"Bibliography "+name)
    print("Recorded inputs",len(record["sources"]),"· references",len(a.references),"· study arms",len(a.completed))
    validate_trace()
    data=produce()
    ensure(data==a.zones,"Archived trajectories and row measurements differ")
    root=ROOT/"viewer/data/controllers"
    for f,expected in assets((root/"zones.json").read_bytes()).items():
        ensure((root/f).read_bytes()==expected.encode("utf8"),"Stale bound "+f)
    lifetime=audit_persistence.produce()
    for f,expected in audit_persistence.assets(lifetime).items():
        ensure((root/f).read_bytes()==expected.encode("utf8"),"Stale sequence audit "+f)
    print(lifetime["all"]["streams"],"sequences · every sequence / intermittent",
          len(lifetime["chronic"]),len(lifetime["occasional"]))
    both=a.limits["pooled"]
    n=sum(r["n"] for r in both["fits"].values())
    print(n,"positions · steady / best fixed / in range / both",
          *(len(both[k]) for k in ("held","possible","within","both")))
    code=coded_certificate.certificate()
    ensure(code==a.memory,"Different mathematical memory example")
    for f,expected in coded_certificate.assets(code).items():
        ensure((root/f).read_bytes()==expected.encode("utf8"),"Stale calibration example "+f)
    print(code["windows"],"constructed windows ·",len(code["inPilot"]),"fixed and inside pilot intervals")
    paired=readout_margin.produce()
    ensure(paired==a.margins,"Paired decisions or angles")
    readout_margin.verify_lean(paired)
    for f,expected in readout_margin.assets(paired).items():
        ensure((root/f).read_bytes()==expected.encode("utf8"),"Stale paired decisions "+f)
    print(paired["identical"],"shared scalar measurements · outcome counts",paired["table"])
    protected=refresh_certificate.check()
    ensure(protected["radius"]==5 and protected["hinges"]==304,"Protected coordinates")
    print("Recurrent decoder",protected["templates"],"template columns and",
          protected["gridSums"],"admissible channel sums")
    bounds=drive_certificate.check(data)
    ensure(sum(b["observations"] for b in bounds)==20880 and
           [b["freshCovered"] for b in bounds]==[True,False,True],"Signed alignment envelope")
    print("Signed alignment bounds checked for 20,880 mixed windows")
    motion=motion_certificate.report()
    ensure((root/"motion_certificate.json").read_bytes()==motion_certificate.encoded(motion).encode("utf8"),
           "Motion certificate calibration")
    ensure(motion_certificate.lean(motion) in (ROOT/"formal/Motion.lean").read_text(encoding="utf8"),
           "Motion proof input bands")
    print("Motion · three fits, four variance choices per fit, two alternatives per fit")
    windows=window_certificate.check()
    ensure(sum(len(r["checks"]) for r in windows.values())==24 and
           all(len(r["plans"])==2 for r in windows.values()),"Overlap certificate")
    dashboard=(ROOT/"viewer/proofs.html").read_text(encoding="utf8")
    guide=(ROOT/"formal/Results.md").read_text(encoding="utf8")
    for seed,r in windows.items():
        base=a.zones["mixed"][seed]["point"]
        missed=[i for i in window_certificate.ROWS if a.zones["camera"][seed]["worst"][i-1]>1.e-5]
        ensure(missed==[24,25,26,30,31,47],"Rolling metrics on saved camera inputs")
        for choice,plan in zip(("Turn","Jerk"),r["plans"]):
            ratio,other=plan["values"]
            j,k=plan["changed"]
            line=f"| {seed} | {choice} | {ratio:.6f} | {k} | {other:.6f} | {plan['free']:.4f} |"
            ensure(line in guide,"Rolling target guide "+seed+" "+choice)
            if choice=="Turn":
                cells=f'<th scope="row">{seed}</th><td>{base[j-1]:.4f} → {ratio:.4f}</td>'
                cells+=f'<td>{base[k-1]:.4f} → {other:.4f}</td>'
                ensure(cells in dashboard,"Rolling target table "+seed)
    print("Seven rolling measures · two target changes necessary and sufficient in each fit")
    results=[extract(k) for k in TOPICS]
    ensure(results==assignment("leanResults","viewer/data/geometry/lean.js"),"Theorem viewer")
    with zipfile.ZipFile(ROOT/"viewer/data/geometry/LST_proofs.zip") as bundle:
        expected={"formal/"+p.name for p in (ROOT/"formal").iterdir()
                  if p.is_file() and p.suffix in (".lean",".json",".md",".py","")}
        ensure(set(bundle.namelist())==expected,"Incomplete verification bundle")
        for name in sorted(expected):
            ensure(bundle.read(name).decode("utf8")== (ROOT/name).read_text(encoding="utf8"),
                   "Bundled proof "+name)
    ensure("torch" not in sys.modules,"This verification should never invoke a model")
    print(a.proof_count,"proof records verified against source digests. Use formal/verify.py for Lean.")


if __name__=="__main__":
    main()
