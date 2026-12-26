"""Build an offline theorem reader from checked Lean sources.

Use after formal/verify.py --record. This step compares checksums and
extracts theorem text. The Lean verification remains a separate step.
"""
import argparse
import hashlib
import json
import io
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FILES=ROOT/"formal"
OUTPUT=ROOT/"viewer/data/geometry/lean.js"
TOPICS={
    "Readouts":("Extrageneralization and criticality","Sensitivity.robust_transfer_iff",
        "How a fixed feature map constrains answers, how the six tasks in Figure 8 relate to this statement and when criticality preserves an informative difference."),
    "LiquidState":("The streaming transformer","seven_observations",
        "Two temporal attention layers, the upper output returned at the next step, the angular memory test and the difference between a direct response and the complete state."),
    "Transmission":("Memory under feedback","Signal.neutral",
        "How a controller can preserve a task feature through arbitrarily many updates, how error changes the recall guarantee and a worked example with two registers."),
    "CodedMemory":("A fixed point with two answers","record_constant",
        "A hidden return integrates half turns and preserves window statistics. An additional decoder repairs fresh errors of five grid units on every return. A six-unit error can erase the pulse."),
    "PowerSpectrum":("Why spectral entropy is fixed","fixed",
        "An affine relabelling of the 96 channels permutes all 49 independent frequency bins. Both normalisation and the final sum are unchanged."),
    "NeutralDelay":("The four-tap boundary","iff_critical",
        "For nonnegative rational taps, a uniform recall margin and bounded amplitude at every delay are possible exactly at unit total gain. The first and second readouts use separate binary coordinates."),
    "Bearing":("Reading out task memory","Audit.measured",
        "When two answers remain correct under angular error, and how often the same 50 measured histories led to different verdicts with different readouts."),
    "Motion":("Compatible motion targets","two_windows",
        "An exact interval check for three calibrated models, with both variance branches at both steps. A separate construction admits new inputs while keeping the prescribed inner products."),
    "Alignment":("Which way can the drive point?","recorded",
        "The size of a hidden step constrains the sign of the drive’s alignment with the previous state. Conservative bands exclude the negative sign for three fits in the mixed cohorts."),
    "Maintenance":("Burn-in and control","Control.invariant_iff",
        "A constant target for an observed interval, then the stronger requirement of a causal policy that maintains constraints as the inputs change."),
    "StateRank":("Capacity of linear readouts","vc_exact",
        "With a zero threshold and class one at equality, the VC dimension equals the state-matrix rank. The scalar assumptions are given in the complete source."),
    "HiddenFeedback":("Equivalent recurrences","Reservoir.six_formulations",
        "Matched updates give the same trajectory. Approximation on a finite horizon uses an explicit universal approximation premise. Learning updates also depend on the objective.")
}


def extract(name):
    src=(FILES/f"{name}.lean").read_text(encoding="utf8")
    report=json.loads((FILES/f"{name}.checks.json").read_text(encoding="utf8"))
    if report["file"]!=f"{name}.lean" or report["sha256"]!=hashlib.sha256(src.encode("utf8")).hexdigest():
        raise ValueError("Recheck "+name)
    titles=TOPICS[name]
    data=[]
    lines=src.splitlines()
    scope=[]
    for i,line in enumerate(lines):
        if line.startswith("namespace "):
            scope.append(line.split()[1])
        if line.startswith("end ") and line.split()[1]!=scope.pop():
            raise ValueError("Unmatched namespace")
        if not line.startswith("theorem "):
            continue
        qualified=".".join(scope+[line.split()[1]])
        end=i+1
        while end<len(lines) and (not lines[end] or lines[end][0].isspace()):
            end+=1
        body="\n".join(lines[i:end]).rstrip()
        deps=report["dependencies"][qualified]
        if set(deps)-{"propext","Classical.choice","Quot.sound"}:
            raise ValueError("Unverified assumption")
        data.append(dict(name=qualified,number=i+1,code=body,deps=deps))
    if (len(data)!=report["public_theorems"] or scope or
            [v["name"] for v in data]!=list(report["dependencies"]) or
            name+"."+titles[1] not in report["dependencies"]):
        raise ValueError("Missing theorem from "+name)
    return dict(file=name,title=titles[0],focus=name+"."+titles[1],about=titles[2],
                version=report["lean"].split(",")[0],theorems=data)


def archive():
    files=[*FILES.glob("*.lean"),*FILES.glob("*.checks.json")]
    files.extend(FILES/k for k in ("README.md","Results.md","lean-toolchain","verify.py"))
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w") as z:
        for f in sorted(files):
            info=zipfile.ZipInfo("formal/"+f.name,date_time=(2026,12,26,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,f.read_text(encoding="utf8").encode("utf8"))
    return out.getvalue()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if set(TOPICS)!={f.stem for f in FILES.glob("*.lean")}:
        raise ValueError("Update the list of topics")
    content=[extract(k) for k in TOPICS]
    script="window.leanResults="+json.dumps(content,separators=(",",":"),ensure_ascii=False)+";\n"
    if a.check:
        if OUTPUT.read_text(encoding="utf8")!=script:
            raise ValueError("Stale proof browser")
    else:
        OUTPUT.parent.mkdir(parents=True,exist_ok=True)
        OUTPUT.write_text(script,encoding="utf8",newline="\n")
    pkg=OUTPUT.with_name("LST_proofs.zip")
    if a.check:
        with zipfile.ZipFile(pkg) as files, zipfile.ZipFile(io.BytesIO(archive())) as wanted:
            if files.namelist()!=wanted.namelist() or any(files.read(f)!=wanted.read(f) for f in wanted.namelist()):
                raise ValueError("Stale proof bundle")
    else:
        pkg.write_bytes(archive())
    print(len(content),"files,",sum(len(k["theorems"]) for k in content),"checked entries")


if __name__=="__main__":
    main()
