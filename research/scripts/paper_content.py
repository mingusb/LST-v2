"""Validated experimental inputs and the shared preprint text."""
from dataclasses import dataclass,field
from pathlib import Path
from statistics import mean
import json
import hashlib

import numpy as np
from build_references import read_sources
from build_proofs import TOPICS
from constant_targets import evaluate as constant_targets

ROOT=Path(__file__).resolve().parents[1]
SHORT="The Liquid State Transformer"
TITLE=SHORT
# Preserve the previously shared PDF link when updating the preprint.
LEGACY="Piloting_a_Probe_Across_the_Event_Horizon"
FILE="Liquid_State_Transformer"
DATE="26 December 2026"
TOLERANCE=1.e-5
SEEDS=("101","202","303")
CITATIONS=("maass","edge","attention","mozer","mingus","vit","vit5","yang",
           "rope","periln","gene","cybenko","werbos","leabra","gonon","pcgrad","kerr","bakun","wright")


@dataclass
class Page:
    slug:str
    label:str
    title:str
    link:tuple|None=None
    content:list=field(default_factory=list)
    def para(self,text):
        self.content.append(("text",text))
    def statement(self,label,body):
        self.content.append(("statement",label,body))
    def heading(self,title):
        self.content.append(("heading",title))
    def formula(self,key):
        self.content.append(("formula",EQUATIONS[key][0]))
    def figure(self,key,caption,alt):
        self.content.append(("plot",key,caption,alt))
    def table(self,header,rows,caption):
        if any(len(row)!=len(header) for row in rows):
            raise ValueError("Unexpected number of columns")
        self.content.append(("table",header,rows,None,caption))


class Measurements:
    """Read the first selected controller, complete replications and matched fits."""
    def __init__(self):
        self.used={}
        self.video=self.load("results/flight_study/summary.json")
        self.configuration=self.load("results/video/p1/101/full/training.json")
        self.completed=[k for k,v in self.video.items() if v["seeds"]==[101,202,303] and
                        all(v["metrics"].get(item,{}).get("seeds")==v["seeds"]
                            for item in ("image","blind","twin","return","after","burn"))]
        if not {"full","no_feedback","no_settling","no_criticality"}<=set(self.completed):
            raise ValueError("Missing matched fits")
        self.confirmations=[self.load("viewer/data/controllers/confirmation.json")]
        a=self.confirmations[0]
        stamp=self.digest("results/controlled_confirm/path_moments/frozen.json")
        if a["trial"]!="path_moments" or stamp!=a["stamp"]:
            raise ValueError("Changed controller selection")
        self.records=a["records"]
        self.fresh=self.load("viewer/data/controllers/fresh.json")
        self.retry=sorted((r for r in self.fresh["results"] if r["name"]=="path_moments"),key=lambda r:r["seed"])
        if any(tuple(str(r["seed"]) for r in rows)!=SEEDS for rows in (self.records,self.retry)):
            raise ValueError("Missing an independent fit")
        for rec,retry in zip(self.records,self.retry):
            for row in (rec["history"],rec["controlled"]):
                self.validate(row,6960,"tight","paired")
            for row in (retry["original"],retry["reserve"]):
                if row["n"]!=96 or row["positions"]!=3840:
                    raise ValueError("Unexpected confirmation bank")
                self.validate(row,3840,"steady","equal")
        self.twins=next(r for r in self.load("viewer/data/controllers/twins.json") if r["name"]=="path_moments")
        if self.twins["seeds"]!=[101,202,303] or self.twins["offsets"]!=[-1,0,1,3,6,9]:
            raise ValueError("Unexpected matched pair test")
        self.series=self.read_pairs()
        self.bearing=self.metric("no_feedback","blind")["delta"]
        if self.bearing["flights"]!=256 or self.metric("no_feedback","twin")["delta"]["flights"]!=64:
            raise ValueError("Mismatched sampling units")
        self.check_bibliography()
        self.check_constants()
        self.check_proofs()
        trace="results/illustrations/lst_state.npz"
        self.digest(trace)
        with np.load(ROOT/trace,allow_pickle=False) as a:
            metadata=json.loads(str(a["meta"]))
            if (metadata["frame"],metadata["seed"],metadata["block"])!=(32,101,0):
                raise ValueError("Check the illustrated forward pass")
            if metadata["max_error"]>2e-4:
                raise ValueError("Archived and illustrated predictions disagree")
            self.register_mass=100*a["attn"][0,:,metadata["patch"],32:].sum(-1)

    def validate(self,r,n,field,paired):
        if (len(r["worst"])!=50 or r.get("vectors",n)!=n or r[paired]!=n*50
                or not all(np.isfinite(r["worst"])) or any(v<0 for v in r["worst"])
                or r[field]!=sum(v<=TOLERANCE for v in r["worst"])
                or r["exact"]!=sum(v==0 for v in r["worst"])):
            raise ValueError("Unverified diagnostic count")

    def check_constants(self):
        folder="viewer/data/controllers/"
        self.zones=self.load(folder+"zones.json")
        report=self.load(folder+"centres.json")
        self.lifetime=self.load(folder+"persistence.json")
        self.margins=self.load(folder+"margins.json")
        if (self.margins["evaluated"]!=[-1,9] or self.margins["heads"]!=["burn_command","control"]
                or self.margins["identical"]!=768000 or sum(self.margins["table"])!=384):
            raise ValueError("Different matched readouts")
        self.motion=self.load(folder+"motion_certificate.json")
        self.memory=self.load(folder+"coded.json")
        if (self.memory["pilot"]!=self.zones["profile"] or self.memory["inPilot"]!=list(range(1,51))
            or self.memory["windows"]!=16384 or self.memory["tolerance"]!=1.e-9
            or self.memory["shallow"]["units"]!=264 or self.memory["shallow"]["noise"]!=343):
            raise ValueError("The construction needs a new audit")
        self.digest("scripts/coded_certificate.py")
        self.digest("src/lrt/kerr/clocked.py")
        self.digest("scripts/check_clocked_cuda.py")
        for file,check in self.memory["sources"].items():
            self.digest(file)
            if hashlib.sha256((ROOT/file).read_text(encoding="utf8").encode()).hexdigest()!=check:
                raise ValueError("Changed memory construction or diagnostic")
        if (self.lifetime["zones"]!=self.used[folder+"zones.json"]
                or self.motion["profile"]!=self.zones["profile"] or
                any(self.lifetime["all"]["lateNoCentre"][i-1]!=self.lifetime["all"]["streams"]
                    for i in self.lifetime["chronic"])):
            raise ValueError("Inconsistent sequence or motion evidence")
        for seed in SEEDS:
            row=self.motion["records"][seed]
            if (row["report"]!=self.digest("results/video/p1/"+seed+"/closed_path/retention_dev/report.json")
                    or len(row["checks"])!=4 or any(r["gap"]<=0 for r in row["checks"].values())
                    or len(row["proposals"])!=2 or any(r["free_dimensions"]!=92 for r in row["proposals"])):
                raise ValueError("Motion study changed")
        import window_certificate
        self.windows=window_certificate.check()
        for name in ("scripts/window_certificate.py","scripts/motion_certificate.py","src/lrt/kerr/repeatable.py"):
            self.digest(name)
        if (set(self.windows)!=set(SEEDS) or any(len(r["checks"])!=8 or
                [p["changed"] for p in r["plans"]]!=[[25,30],[25,47]] for r in self.windows.values())):
            raise ValueError("Changed rolling window result")
        self.limits=constant_targets(self.zones)
        if (report["source"]!=self.used[folder+"zones.json"] or
            report["groups"]!=self.limits or report["threshold"]!="1/100000"):
            raise ValueError("Stale constant-target comparison")
        for bank,records,arm in (("camera",self.retry,"reserve"),("mixed",self.records,"controlled")):
            for run in records:
                seed=str(run["seed"])
                count=self.zones[bank][seed]
                if count["worst"]!=run[arm]["worst"] or count["point"]!=next(
                    item["point"] for item in self.retry if str(item["seed"])==seed):
                    raise ValueError("Extrema refer to a different experiment")
                fit=self.limits[bank]["fits"][seed]
                if fit["held"]!=fit["possible"]:
                    raise ValueError("A new centre would change the result")

    def check_proofs(self):
        self.proof_count=0
        for name in TOPICS:
            item=self.load("formal/"+name+".checks.json")
            source="formal/"+name+".lean"
            code=(ROOT/source).read_text(encoding="utf8")
            canonical=hashlib.sha256(code.encode("utf8")).hexdigest()
            self.digest(source)
            if (item["file"]!=name+".lean" or item["sha256"]!=canonical or
                len(item["dependencies"])!=item["public_theorems"] or
                item["public_theorems"]!=code.count("#print axioms ") or
                any(set(deps)-{"propext","Quot.sound","Classical.choice"} for deps in item["dependencies"].values())):
                raise ValueError("Missing or outdated proof record for "+name)
            self.proof_count+=item["public_theorems"]

    def check_bibliography(self):
        allrefs=read_sources()
        check=self.load("results/references.json")
        if (check["database_sha256"]!=self.digest("docs/sources.json")
               or len(allrefs)!=check["total"] or not all(r["ok"] for r in check["records"])):
            raise ValueError("Unverified source database")
        refs={r["key"]:r for r in allrefs}
        self.references=[refs[key] for key in CITATIONS]

    def digest(self,path):
        with (ROOT/path).open("rb") as stream:
            self.used[path]=hashlib.file_digest(stream,"sha256").hexdigest()
        return self.used[path]

    def load(self,path):
        self.digest(path)
        return json.loads((ROOT/path).read_text(encoding="utf8"))

    def metric(self,key,item):
        val=self.video[key]["metrics"][item]
        if val["seeds"]!=[101,202,303] or abs(mean(val["by_seed"])-val["mean"])>1.e-7:
            raise ValueError(f"Unbalanced estimate for {key} {item}")
        return val

    def value(self,key,item):
        return f"{self.metric(key,item)['mean']:.2f}"

    def read_pairs(self):
        out={}
        times=None
        for arm in ("full","no_feedback","no_settling","no_criticality"):
            rows=[]
            for seed in SEEDS:
                path=f"results/video/p1/{seed}/{arm}/scores/twins.npz"
                self.digest(path)
                with np.load(ROOT/path) as data:
                    x=np.stack([data[f"t{t:+}"].astype(float) for t in self.twins["offsets"]])
                    if x.shape!=(6,128) or not np.isfinite(x).all():
                        raise ValueError("Invalid paired trajectories")
                    if times is not None and not np.array_equal(times,data["return_frame"]):
                        raise ValueError("Tracker return times differ")
                    times=data["return_frame"]
                    rows.append(.5*(x[:,:64]+x[:,64:]))
            out[arm]=np.stack(rows)
            for idx,key in [(0,"twin"),(1,"return"),(-1,"after")]:
                if not np.allclose(out[arm][:,idx].mean(1),self.metric(arm,key)["by_seed"],atol=1.e-5,rtol=0):
                    raise ValueError("Paired raw data disagree with the reported means")
        a=out['no_criticality']-out['full']
        if not np.all(a[:,-1].mean(1)>0):
            raise ValueError("Check sign of each paired difference")
        return out


EQUATIONS={
"coded":("hₜ,ⱼ = mₜ(1, 1, 1) + (Aⱼ, Bⱼ, Bⱼ) + 1{j=0} a qₜ(0, 1, −1)",
r"""\begin{equation}
 h_{t,j}=m_t(1,1,1)+(A_j,B_j,B_j)+\mathbf{1}_{\{j=0\}}\,a q_t(0,1,-1).
 \label{eq:code}
\end{equation}"""),
"memory_gain":("mₜ₊₁ = w₀mₜ + w₁mₜ₋₁ + w₂mₜ₋₂ + w₃mₜ₋₃",
r"""\[
 m_{t+1}=w_0m_t+w_1m_{t-1}+w_2m_{t-2}+w_3m_{t-3}.
\]"""),

"self":("G(x,s) = D σ(Wₓ x + Wₛ s + b)\nWₕₕ = Wₛ D      hₜ = σ(Wₓ xₜ + Wₕₕ hₜ₋₁ + b)      sₜ = D hₜ",
r"""\[
 \begin{aligned}
 G(x,s)&=D\,\sigma(W_x x+W_s s+b), \qquad W_{hh}=W_sD,\\
 h_t&=\sigma(W_x x_t+W_{hh}h_{t-1}+b),\qquad s_t=D h_t .
 \end{aligned}
\]"""),
"leabra":("e = x⁺y⁺ − x⁻y⁻      p = max(e, 0)      n = max(−e, 0)\nQ(w) = ½ky⁺(w − x⁺)² + ½(1 − k)[p(1 − w)² + nw²]",
r"""\[
 \begin{aligned}
 e&=x^+y^+-x^-y^-, \qquad p=\max(e,0), \qquad n=\max(-e,0),\\
 Q(w)&=\tfrac{1}{2} k y^+ (w-x^+)^2+
       \tfrac{1}{2}(1-k)\left[p(1-w)^2+n w^2\right].
 \end{aligned}
\]"""),
"vision":("aᵢⱼ = exp(qᵢ · kⱼ / 4) / Σₗ exp(qᵢ · kₗ / 4)     uᵢ = Σⱼ aᵢⱼ vⱼ",
r"""\[
 a_{ij}=\frac{\exp(q_i^\mathsf{T} k_j/4)}
              {\sum_{\ell=1}^{36}\exp(q_i^\mathsf{T}k_\ell/4)},\qquad
 u_i=\sum_{j=1}^{36} a_{ij}v_j .
\]"""),
"propagate":("δSₜ₊ₖ ≈ Jₜ₊ₖ ⋯ Jₜ₊₁ δSₜ      Jₜ = ∂Sₜ / ∂Sₜ₋₁",
r"""\begin{equation}
 \delta S_{t+k}\simeq J_{t+k}\cdots J_{t+1}\,\delta S_t,
 \qquad J_t=\left.\frac{\partial S_t}{\partial S_{t-1}}\right|_{x_t}.
 \label{eq:propagate}
\end{equation}"""),
"gate":("N(v, b) = ‖b‖ v / (‖v‖ + ε)\nwₜ = βₜ ⊙ bₜ + αₜ ⊙ N(hₜ₋₁, bₜ)\nzₜ = N(wₜ, bₜ)",
r"""\begin{equation}
 \begin{aligned}
 N(v,b)&=\frac{\lVert b\rVert_2}{\lVert v\rVert_2+\varepsilon}\,v ,\\
 w_t&=\beta_t\odot b_t + \alpha_t\odot N(h_{t-1},b_t),
 \qquad z_t=N(w_t,b_t).
 \end{aligned}
 \label{eq:gate}
\end{equation}"""),
"step":("(hₜ, Cₜ) = F(zₜ, Cₜ₋₁)       ŷₜ₊₁ = R(hₜ, xₜ)",
r"""\begin{equation}
 (h_t,C_t)=F_\theta(z_t,C_{t-1}),\qquad
 \hat y_{t+1}=R_\theta(h_t,x_t).
 \label{eq:step}
\end{equation}"""),
"drift":("Dⱼ = max over sequences i and times t of |mᵢₜⱼ − b*ⱼ| / sⱼ",
r"""\begin{equation}
 D_j=\max_{i,t}\frac{|m_{itj}-b_j^\ast|}{s_j}.
 \label{eq:drift}
\end{equation}"""),
"affine":("zₜ = β(bₜ) ⊙ bₜ + α W hₜ₋₁ + uₜ\nhₜ = A₂ A₁ zₜ + r(Cₜ₋₁)       ∂hₜ / ∂hₜ₋₁ = α A₂ A₁ W",
r"""\begin{equation}
 \begin{aligned}
 z_t &=\beta(b_t)\odot b_t+\alpha W h_{t-1}+u_t,\\
 h_t &=A_2A_1 z_t+r(C_{t-1}), \qquad
 \left.\frac{\partial h_t}{\partial h_{t-1}}\right|_{b_t,C_{t-1},u_t}
       =\alpha A_2 A_1 W.
 \end{aligned}
 \label{eq:local}
\end{equation}"""),
"correction":("δu = −Aᵀ (A Aᵀ + λ I)⁻¹ f(u)       A = ∂f / ∂u",
r"""\begin{equation}
 \delta u=-A^\mathsf{T}(AA^\mathsf{T}+\lambda I)^{-1} f(u),
 \qquad A=\frac{\partial f}{\partial u}.
 \label{eq:control}
\end{equation}"""),
"pairs":("d(θ, φ) + d(θ, φ + π) = π",
r"""\begin{equation}
 d(\theta,\phi)+d(\theta,\phi+\pi)=\pi.
 \label{eq:pairs}
\end{equation}""")
}


def base_article(m):
    pages=[]

    def section(slug,number,short,title,link=None):
        label=f"{number}   {short}" if number else short
        pages.append(Page(slug,label,title,link))
        return pages[-1]

    def estimate(arm,item):
        d=m.metric(arm,item)["delta"]
        return f"{d['difference']:.2f}° (95% interval {d['low']:.2f}° to {d['high']:.2f}°)"

    v=m.value
    records=m.records
    fresh=m.retry
    shared=[{j for j,gap in enumerate(r["reserve"]["worst"],1) if gap<=TOLERANCE}
            for r in fresh]
    if not all(s==shared[0] for s in shared):
        raise ValueError("Different sets of maintained metrics in the camera experiment")
    kept=len(shared[0])
    trials=sum(r["reserve"]["positions"] for r in fresh)
    before,after=[sum(x>0 for x in scores) for scores in m.margins["jointMargins"]]
    if before!=29 or after!=48 or trials!=11520:
        raise ValueError("Check the number of matched pairs or forecasts")
    mass=m.register_mass

    p=section("abstract",None,"Abstract",TITLE)
    p.para(f"The Liquid State Transformer (LST) recirculates its outputs on a tapped delay line. We use 50 measures of criticality to burn in the LST and keep it near the edge of chaos during inference. How long can the LST remember a bit? We represent the bit by +1 or −1. Starting with four copies, we repeatedly take a weighted sum of the last four outputs. If the weights are nonnegative and add up to one, we get the original value back at every step. If the sum is smaller, the signal fades. If it is larger, the signal grows in magnitude without bound. In a 96-channel LST, two readouts trained on the same examples learn to answer different questions. We obtain this extrageneralization while holding all 50 measures constant. We also train an LST to estimate a simulated probe’s direction from images and instrument readings. On 64 pairs of trajectories with identical recent observations, mean angular error falls from 90° without feedback to {v('full','twin')}° with feedback. With a controller, three independently trained LSTs maintain the same {kept} measures at their burn-in values within tolerance on 96 new trajectories.")

    p=section("introduction",1,"Introduction","Introduction")
    p.para("Suppose we train two neural networks on exactly the same examples, including the answers. We want one network to report the first bit in a sequence and the other to report the last. How do we tell them which is which?")
    p.para("We train on 00 and 11. The answers are 0 and 1 for both networks. We test on 01 and 10. The answers now differ on every example.")
    p.para("Use one recurrent network with two readouts. Connect the first readout to a unit which remembers the first bit and the second to a unit which responds to the most recent bit. Each readout has seen both possible values of its input. Hence any two deterministic readouts that fit the training set answer both questions correctly on the test set.")
    p.para("Maass, Natschläger and Markram [1] trained six readouts of a liquid state machine to perform six computations simultaneously. They used the term extrageneralization for the additional generalization due to the inherent bias of the circuit. In our example we can identify the source of this bias exactly. The wiring determines which function each readout learns.")
    p.para("How do we get a unit to remember the first bit indefinitely while the rest of the network continues to compute? Legenstein and Maass [2] studied the ability of neural circuits to distinguish inputs and generalize near the edge of chaos. We use this idea to design a Transformer [3] with recirculation [4] and criticality objectives [5].")

    p=section("theory",2,"Extrageneralization","Extrageneralization and memory",
              ("Explore the 96-channel construction","proofs.html#clocked"))
    p.heading("Remembering one bit")
    p.para("Let −1 represent a 0 and +1 represent a 1. Write four copies of the first bit onto a delay line. At each step we multiply the four stored values by their respective weights, add the products, and replace the oldest value with the result. We denote the newest value by mₜ.")
    p.formula("memory_gain")
    p.para("For example, start with four copies of +1. Give each a weight of 1/4. We get +1 back, and can repeat the operation indefinitely. With weights of 1/8 we get 1/2 on the first update. With weights of 1/2 we get 2.")
    p.para("Why worry if the signal fades as long as it has the right sign? We want to read the bit after a million steps with the same precision we used after one.")
    p.statement("Proposition 1.","Let the four weights be nonnegative rational numbers. If their sum is one, the memory retains its initial value. A smaller sum causes the signal to approach zero. A larger sum causes its magnitude to grow without bound.")
    p.statement("Proof.","Let s be the sum of the weights. If s is less than one, after four steps we have replaced every value on the delay line. The largest absolute value is now at most s times the previous maximum. Repeating this argument shows that the signal approaches zero. Eventually even an arbitrarily small error can reverse its sign.")
    p.para("If s exceeds one, the smallest absolute value increases at least s-fold every four steps since all four signs agree. If s equals one, averaging four copies of either value returns that value. A reading error smaller than one in magnitude can never reverse the sign.")
    p.para("At s = 1, add the same amount to each of the four values. Every subsequent output changes by exactly that amount. With unequal changes, the error can never exceed the largest initial change in magnitude. The Lean 4 supplement verifies this boundary between contraction and expansion.")

    p.heading("Keeping 50 measurements constant")
    p.para("We arrange 96 channels in 32 triples. Their overall mean stores the first bit. To write the current bit we add a pulse to the second channel of a triple and subtract it from the third. At each step we move to the next triple.")
    p.formula("coded")
    p.para("Here j is the offset from the active triple and A and B are fixed patterns of mean zero. Subtracting the sum of the third channels from the sum of the second gives 2a qₜ, twice the signed pulse. We use a = 172/256 and start the mean at ±307/256. The weights, from newest to oldest, are 7/64, 19/64, 19/64 and 19/64. Since 7 + 19 + 19 + 19 = 64, the mean stays fixed.")
    p.para("With a change in the output weights we can use the same circuit to keep track of a direction. Each input tells us whether to make a half turn. We read the previous direction, reverse it if instructed to do so and write it back. Changing the first instruction reverses every subsequent answer, however many identical instructions follow it. No fixed number of recent instructions suffices.")
    p.para("In eight consecutive states the eight pulses occur in different triples. Changing any one sign simply interchanges two columns of the entire eight-state matrix. We also order the channels so that advancing the pattern and reversing a pulse permute the spatial Fourier powers. Consequently the spectral entropy is unchanged. The supplement gives the channel ordering, the three attention heads, the readouts and the linear maps.")
    p.para(f"We chose the patterns and weights using the calibration ranges described in section 4. The {m.memory['windows']:,} possible windows comprise 32 positions, 256 strings of eight bits and two signs of the initial cue. Evaluating the 50 measures in double precision for these windows and checking both possible next signs, we obtain all 50 within their respective ranges. The largest departure from a single reference is less than 1e-9 calibration units. The activity of the network changes at every step.")


    p=section("architecture",3,"Architecture","The recurrent state of the Liquid State Transformer",
              ("Follow one patch through the ViT","#patchLab"))
    p.para("We specified the weights of the LST in section 2. We now learn them by training an LST on movies. Figures 1 and 2 show the activity of the trained network in response to a single frame.")

    p.heading("The vision transformer")
    p.para("We divide a 64 × 32 RGB image into 32 nonoverlapping 8 × 8 patches. Our vision transformer (ViT) [6] has six blocks of width 48. We use independent weights in successive blocks. For recent comparisons of ViT architectures and weight sharing see [7, 8].")
    p.para("Each patch contributes three 48-element vectors. We compute the first by subtracting 0.15 from each color value, multiplying by four and projecting the 192 values linearly with a bias. The second is a learned position vector. To compute the third we average each color in each quadrant of the patch. From the 12 averages we obtain 24 second-order products and 16 sine and cosine pairs. We project the resulting 56 features onto 48 units and add the three vectors.")
    p.figure("vision","Activity of the ViT. (a) We select the patch with the largest variance in intensity in frame 32. (b) Each of the 36 rows corresponds to a patch or a register, and each column to one of 48 units. (c) The three heads attend to different parts of the image for exactly the same query patch. The four squares below each image give the weights on the registers. We plot the square root of each attention weight.","One measured image patch, the three contributions to its embedding, all six layers of patch and register activity, and the three attention maps for that patch.")
    p.para("We append four learned register vectors to the 32 patches. Each of three attention heads computes a normalized 16-element query and key per token and applies a two-dimensional rotary position encoding [9]. For query i the contribution of value j is proportional to the exponential of the inner product of the query and key divided by four.")
    p.formula("vision")
    p.para(f"In figure 1(c) the three heads assign {mass[0]:.1f}%, {mass[1]:.1f}% and {mass[2]:.1f}% of the attention of the selected patch to the four registers. Each block projects the concatenated head outputs back onto 48 units and applies a 48 × 192 × 48 feedforward network with a Gaussian error linear unit. Each residual update has a learned gain per channel.")
    p.para("We discard the registers after the sixth block and project each normalized patch onto eight units. Thus we have 32 × 8 = 256 outputs, which we map to a 96-element vector. We combine it with the encoded instrument readings and a flag indicating whether an image was available. The normalized result is bₜ. A learned vector substitutes for the image representation when the camera is off.")

    p.heading("Recirculating the outputs")
    p.para("The delay line contains outputs of the top temporal layer. At time t the first tap supplies hₜ₋₁. We normalize this vector to the length of bₜ, gate the two vectors independently and normalize their sum. The first observation passes through unchanged.")
    p.formula("gate")
    p.para("We use ε = 1e-5. The gates αₜ and βₜ operate componentwise and have upper bounds of 0.35 and 1, respectively. Let C denote the cached keys and values. The two temporal layers F produce the output which goes back onto the delay line. A separate readout R predicts the next observation.")
    p.formula("step")
    p.figure("state","One update of the LST. (a) Each column gives the eight outputs of a patch in figure 1. (b) The gate receives the output at time 31. The outlined channel receives the largest absolute contribution from this output. The bottom row goes onto the delay line at time 32. (c) Each row gives one head’s attention to the four indicated positions. The image prediction is for time 33.","Activity at the 96 channels of the encoder, gate and temporal layers, with the attention paid to four positions and the prediction of the following image.")
    p.para("Each temporal layer has 96 units and four heads, with rotary position encoding [9] and normalization around the sublayers [10]. Each head can attend to four positions, including the current one. Thus the second layer at t can use first-layer outputs as far back as t − 3, and each of these can depend on three still earlier inputs. Without the delay line, at most seven observations can affect the answer. With the delay line, the output at t − 6 can itself depend on the output at t − 7.")
    p.para("The image readout predicts a displacement field and resamples the current image. It learns how much of this estimate to combine with a direct RGB prediction from the recurrent state. When there is no image we use the direct prediction.")

    p.heading("Learning")
    p.para("Once the next observation is available during training, we project the prediction error back onto the top layer, rescale the corrected activity and recompute the gate. Following generalized recirculation [11], we train the two activations to approximate their corrected values, holding the latter fixed when differentiating. We also penalize the cosine distance between the error projection and the transpose of the output weights. At inference there is one forward update per observation in this model.")

    p.heading("Equivalence of the recurrences")
    p.para("Consider a three-layer network G with a linear decoder D. We can substitute the previous decoded state directly into the equation for the hidden layer.")
    p.formula("self")
    p.para("The product of Wₛ and D is a square matrix connecting the hidden layer to itself. Substitution gives exactly the same sequence for every input sequence, provided the initial states agree. In particular, 264 rectified linear units suffice to implement the circuit in section 2. The network locates the active triple from the peak in A. It requires no clock input.")
    p.para("For a continuous Transformer update on a compact domain we can instead use a sufficiently wide sigmoidal network [12]. Given an error tolerance and a finite sequence length, uniform continuity lets us choose the one-step accuracy required to meet that tolerance throughout the sequence, provided the states stay in the domain with room for the approximation error.")
    p.para("The Lean supplement gives the corresponding identities for a residual return [4], a reciprocal connection [11], a tapped delay line and the graph unrolled for backpropagation through time [13]. The identities apply when the connections implement the same update. For Leabra [14] we derive a local quadratic whose gradient gives the weight change when the two phases are held fixed. The supplement also constructs a delay line in a sparse echo state network [15] and gives conditions for a liquid state machine to compute the same function.")

    p=section("calibration",4,"Burn-in","Burn-in and maintenance of criticality",
              ("Examine the 50 measures","criticality.html"))
    p.para("In section 2 we knew which linear combination of the 96 outputs to maintain. In a trained network we generally do not know this in advance. We use 50 measures of criticality as objectives for keeping the LST near the edge of chaos. They include singular values of local derivatives, the distribution of attention, statistics of the activity across units and changes in the activity over eight consecutive steps.")
    p.para("For each measure j we take the fifth and 95th percentiles obtained with a pilot network. The unit of measurement sⱼ is half the distance between them, with a lower bound of one tenth of the original design scale. During burn-in we penalize excursions outside these limits and apply a smaller penalty for distance from an observed reference. We remove conflicting gradient components by projection [16].")
    p.para("We measure the resulting LST on 384 eight-state windows. We select the observed vector b* nearest the vector of componentwise medians in weighted, scaled absolute distance. Selecting an actual observation gives us 50 values which the network has attained simultaneously. Can it attain them a second time?")
    p.formula("drift")
    p.para("Here mᵢₜⱼ is measurement j at step t of sequence i. We count j as maintained if Dⱼ ≤ 1e-5. A single excursion in any sequence eliminates that measure from the count. We score quantities which require an outcome only after the outcome is available.")

    p.heading("Controlling the input to a frozen LST")
    p.para("We trained a second LST in which each temporal layer is linear in its current input and nonlinear in the contents of its cache. Each head queries the cache using the last stored value and attends to three previous values and a zero vector. We append the new key and value after computing the output. The immediate effect of the returned output can now be calculated explicitly.")
    p.formula("affine")
    p.para("Here W is the return matrix, α a learned scalar, A₁ and A₂ the two layer matrices, r the contribution of the caches and uₜ an additive correction. Freezing the weights fixes the indicated partial derivative. A change in the contents of either cache can affect later outputs.")
    p.para("We allow two adjustments, one to the encoded observation and one to the mixed input. We solve jointly for seven quantities available before the next observation arrives. These are variance, kurtosis, spatial spectral entropy, relative layer and gate changes, and the alignments of the drive with the current and previous outputs. We include a penalty for moving the predicted pose. For the combined residual f and the two adjustments collected in u, a damped least squares step is")
    p.formula("correction")
    p.para("We evaluate candidate adjustments from the same incoming state in double precision. We then execute the selected command in single precision. Only this computation updates the delay line and caches. The readout uses the normalized output and its differences from the normalized outputs one and three steps earlier.")


    p=section("results",5,"Results","Results",("Inspect the matched trajectories","study.html"))
    p.heading("Memory for direction")
    p.para("We simulated a probe orbiting a rotating black hole [17, 18] and imaged a luminous disk against a fixed star field [19]. The LST predicts the next image and the azimuth of the probe. One instrument measures the change in azimuth. We add a fixed bias per trajectory and independent noise per measurement, with standard deviations of 0.025 and 0.018 radians, respectively. A star tracker supplies an absolute direction initially and again after each revolution.")
    p.para(f"We partitioned whole trajectories before drawing clips. We trained the {m.configuration['params']:,} parameters of the LST in section 3 on a GPU with seeds 101, 202 and 303. We used AdamW, a maximum learning rate of 0.0009 and batches of 16 sequences of length 20. We performed 120 burn-in updates, 3,200 updates with observed inputs and 440 updates in which the last four inputs were predictions. We applied the criticality penalty every 64 updates during task training.")
    p.para("We can measure the contribution of the delay line exactly in one respect. Rotate the initial position and momentum of a probe by 180° and supply both probes with the same measured changes in azimuth. Show the LST the first eight images from each probe and then turn off the cameras. We constructed 64 such pairs and verified that the last eight input vectors agreed within each pair immediately before the tracker supplied a new direction and again nine steps after it did so.")
    p.para("Any function of these eight vectors gives the same answer θ for both probes. For true azimuths φ and φ + π and shorter angular distance d,")
    p.formula("pairs")
    p.para("Hence the mean error for each pair is exactly 90°, regardless of the number of parameters in the function or the amount of training data.")
    p.figure("memory","Mean absolute error in azimuth for 64 pairs of trajectories and three independent fits. At step zero both networks receive a new absolute direction from the star tracker. Nine steps later the measurement is outside the attention window of both networks.","The model with no feedback reaches 90 degrees of error on the two matched observations. Its error drops sharply when the tracker supplies an absolute direction. The LST retains information about the direction after it leaves the attention window.")
    p.para(f"Immediately before the new reading the LST obtains {v('full','twin')}° and the retrained Transformer without the return obtains {v('no_feedback','twin')}° (figure 3). The latter actually does better when the tracker supplies the direction, {v('no_feedback','return')}° versus {v('full','return')}°. Nine steps later its error is again {v('no_feedback','after')}°. The LST obtains {v('full','after')}°.")
    p.para(f"Removing the return also removes the training correction. Retaining the return and omitting only the correction gives {v('no_settling','twin')}° before the reading and {v('no_settling','after')}° nine steps later. The LST retains the earlier direction even when we omit the training correction.")
    p.para(f"We also retrained the LST with the delay line and task training intact, omitting burn-in and the periodic criticality penalty. The reduction in error with the criticality objectives was {estimate('no_criticality','twin')} before the reading. Nine steps later the reduction was {estimate('no_criticality','after')}. We averaged the differences over fits and resampled the 64 pairs 4,000 times. The intervals give the 2.5th and 97.5th percentiles for this exploratory comparison.")

    p.heading("Maintenance during inference")
    p.para("For the LST in section 4 we performed 960 additional training updates. Every eighth update included gradients from all 50 measures on a separate example. We also penalized deviations in 20 measures on every eight-state window. We froze the encoder, recurrent network and image predictor and fitted the tapped readout separately with and without input control. We selected the controller on development sequences from the first fit. The archived controller evaluations used one CPU thread.")
    hist=mean(r["history"]["cohorts"][0]["angle_deg"] for r in records)
    ctrl=mean(r["controlled"]["cohorts"][0]["angle_deg"] for r in records)
    counts=lambda arm:[r[arm]["tight"] for r in records]
    if len(set(counts("history")))!=1:
        raise ValueError("Recheck the uncontrolled count")
    a,b,c=counts("controlled")
    p.para(f"We scored 6,960 predictions per fit on sequences with and without instrument readings, predicted inputs, rapid motion and changes in sampling rate. With fixed weights alone the LST maintained {counts('history')[0]} measures. With input control it maintained {a}, {b} and {c} for the three fits. On the 32 camera-only sequences mean angular error increased from {hist:.2f}° to {ctrl:.2f}°.")
    calls=sum(len(r["events"]) for r in fresh)
    p.para(f"We allowed a second attempt whenever the largest scaled residual exceeded 4e-6, increasing the permitted correction by a factor of 1.5. We fixed this rule and generated 96 additional camera-only trajectories. Only {calls} of {trials:,} forecasts required a second attempt. For seed 202, retrying a single correction increased the number of measures maintained from 30 to {kept}. All three fits maintained the same {kept} measures (table 1).")
    p.table(["Seed","Retries","Before","After","Error before","Error after"],
        [[r["seed"],str(len(r["events"])),str(r["original"]["steady"]),str(r["reserve"]["steady"]),
          f"{r['original']['angle_deg']:.4f}°",f"{r['reserve']['angle_deg']:.4f}°"] for r in fresh],
        "Table 1. For each fit we repeat the same 3,840 forecasts, allowing the controller to retry a correction. Columns 3 and 4 give the number of measures maintained out of 50. The last two columns give mean absolute error in azimuth.")
    p.para(f"Would a different burn-in value help? For a measure ranging from L to H, the best possible constant is (L + H)/2 and its largest error is (H − L)/2. Even choosing a separate constant for each measure and fit after seeing all the forecasts recovers none of the remaining {50-kept} measures.")
    p.para(f"We also compared two readouts of the same controlled LST. We required errors below 90° on both members of a pair at both matched times in all three fits. The post-burn readout succeeded on {before} of 64 pairs and the trained readout on {after}. All {m.margins['identical']:,} measurements of criticality were identical.")

    p=section("discussion",6,"Discussion","Discussion")
    p.para("The two-bit example gives us a way of specifying what a recurrent network should generalize. The two readouts have identical training sets. Yet we can predict their answers to every remaining question from the way we connect them.")
    p.para("There are many ways of remembering a bit. In the 96-channel LST we can report the last instruction or the cumulative effect of every instruction since the first one. Changing the connections changes the computation. All 50 measures remain the same.")
    p.para("We can also ask which values to use for burn-in. Suppose we measure the distance the state moves at each step and the angle through which it turns. We have already specified how much its velocity changes. We used seven related measures of motion and activity to work out how many of their burn-in values we would have to change. For each of the three fits, we can keep five and choose the other two within the pilot ranges. The supplement shows how to construct arbitrarily long sequences of states satisfying all seven and why changing one value cannot suffice.")
    p.para("Which combinations of units remember the direction of the probe? To answer this question we would perturb a pair of states which give different bearings and follow the difference through the delay line, the attention caches and the controller. In section 2 we know exactly which combination to follow. Finding it in the trained LST would let us measure how close the memory used by the readout is to the edge of chaos.")

    p=section("availability",7,"Supplement","Data and code availability",
              ("Inspect the analyses and Lean proofs","proofs.html"))
    p.para("The LST Flight Lab includes the movies, measured activations, ablations and results for each fit. The repository includes the PyTorch implementation, simulation, evaluations, Lean 4 proofs and weights for the 96-channel example.")
    p.heading("Acknowledgments")
    p.para("Development began with Google Antigravity. OpenAI Codex assisted with the implementation, simulations, formal proofs, analysis, reference preparation and writing. This preprint is a proofreading copy.")
    return pages
