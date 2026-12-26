"""Compile the research proofs and audit the dependencies of every public theorem."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
ALLOWED={"propext","Quot.sound","Classical.choice"}


def theorem_names(code):
    names=[]
    namespaces=[]
    for line in code.splitlines():
        if line.startswith("namespace "):
            namespaces.append(line.split()[1])
        if line.startswith("end "):
            if not namespaces or line.split()[1]!=namespaces.pop():
                raise ValueError("Unmatched namespace")
        if line.startswith("theorem "):
            names.append(".".join(namespaces+[line.split()[1]]))
    if namespaces or not names or len(set(names))!=len(names):
        raise ValueError("Incomplete or duplicate theorem list")
    return names


def run(lean,*args):
    options={"cwd":str(HERE),"env":dict(os.environ,LEAN_NUM_THREADS="1"),
             "stderr":subprocess.STDOUT,"stdout":subprocess.PIPE}
    if os.name=="nt":
        options["creationflags"]=subprocess.CREATE_NO_WINDOW
    p=subprocess.run([lean,*args],**options)
    text=p.stdout.decode("utf8",errors="replace").replace("\r\n","\n")
    if p.returncode or any(t in text for t in ("error:","warning:","sorryAx")):
        raise RuntimeError(text[:3800])
    return text


def check(lean,name):
    path=HERE/name
    src=path.read_text(encoding="utf8")
    # This source uses ordinary constructive proofs and Lean core tactics.
    if re.search(r"(?m)^\s*(?:axiom|unsafe|opaque|extern|set_option|sorry|admit)\b",src):
        raise ValueError("Unexpected declaration or placeholder")
    version=run(lean,"--version").strip()
    want=(HERE/"lean-toolchain").read_text(encoding="utf8").strip().split(":v")[-1]
    if "version "+want+"," not in version:
        raise ValueError(f"Expected Lean {want}, found {version}")
    output=run(lean,"-j1",path.name)
    observed={}
    for line in output.splitlines():
        match=re.fullmatch(r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])",line)
        if not match:
            if line.strip():
                raise ValueError("Unexpected compiler output "+line)
            continue
        key=match[1]
        deps=match[2].split(", ") if match[2] else []
        if key in observed or set(deps)-ALLOWED:
            raise ValueError("Unexpected dependency or duplicate check for "+key)
        observed[key]=deps
    names=theorem_names(src)
    if set(names)!=set(observed):
        raise ValueError("Unmatched dependency checks "+str(set(names)^set(observed)))
    return {"file":name,"sha256":hashlib.sha256(src.encode("utf8")).hexdigest(),
            "lean":version,"public_theorems":len(names),
            "dependencies":{k:observed[k] for k in names}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lean",default="lean")
    p.add_argument("--record",action="store_true")
    options=p.parse_args()
    for src in sorted(HERE.glob("*.lean")):
        report=check(options.lean,src.name)
        if options.record:
            src.with_suffix(".checks.json").write_text(
                json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf8",newline="\n")
        print(src.name, report["public_theorems"],"checked theorems",report["sha256"][:14])


if __name__=="__main__":
    main()
