"""Render measured activations at a single time without schematic stand-ins."""
import json
import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap, PowerNorm,Normalize
from matplotlib.patches import Rectangle,FancyArrowPatch

INK="#152433"
TEXT="#344450"
ACCENT="#007264"
MARK="#e14240"
W=452.
SIGNED=LinearSegmentedColormap.from_list("signed",["#183f79","#77a6c6","#fcfcf9","#cf8050","#7b250c"])
PROB=LinearSegmentedColormap.from_list("mass",["#f7faf9","#afd4c8","#369b98","#1b527d","#100e37"])


class Plate:
    """Coordinates in typographic points, origin at the upper left."""
    def __init__(self,height):
        self.height=height
        self.fig=Figure(figsize=(W/72,height/72),facecolor="white")
        self.ax=self.fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(height,0))
        self.ax.set_axis_off()

    def note(self,x,y,text,size=9,align="left",weight="normal",colour=TEXT):
        self.ax.text(x,y,text,ha=align,va="center",fontsize=size,fontweight=weight,
                     color=colour,clip_on=False)

    def section(self,y,code,title):
        self.note(2,y,"("+code+")",10,"left","bold",INK)
        self.note(25,y,title,10,"left","bold",INK)

    def line(self,x,y,x1,y1,colour=INK,width=.7,**kw):
        self.ax.plot([x,x1],[y,y1],color=colour,linewidth=width,solid_capstyle="butt",**kw)

    def arrow(self,x,y,x1,y1,colour=INK):
        self.ax.add_patch(FancyArrowPatch((x,y),(x1,y1),arrowstyle="-|>",
                 mutation_scale=8,shrinkA=0,shrinkB=0,color=colour,lw=.8))

    def frame(self,x,y,w,h,c=INK,thick=.55):
        self.ax.add_patch(Rectangle((x,y),w,h,facecolor="none",edgecolor=c,lw=thick,zorder=4))

    def image(self,x,y,w,h,data,cmap=None,norm=None):
        # Draw each sensor pixel, matrix entry and attention cell independently.
        self.ax.imshow(data,extent=(x,x+w,y+h,y),aspect="auto",origin="upper",
                       interpolation="nearest",cmap=cmap,norm=norm,resample=False,zorder=0)

    def key(self,x,y,w,cmap,norm,values,formatter):
        a=norm.inverse(np.linspace(0.,1.,250)).reshape(1,-1)
        self.image(x,y,w,5,a,cmap,norm)
        for val in values:
            dx=x+float(norm(val))*w
            self.line(dx,y+5,dx,y+8)
            self.note(dx,y+14,formatter(val),7.2,"center")

    def divider(self,y):
        self.line(1,y,W-1,y,"#c1c9ce",.55)


def signed_scale(x,quantile=.99):
    bound=float(np.quantile(np.abs(x),quantile))
    return Normalize(-bound,bound,clip=True)


def select(p,x,y,w,ix):
    a=x+w/8*(ix%8)
    b=y+w/8*(ix//8)
    p.frame(a,b,w/8,w/8,"white",2.5)
    p.frame(a,b,w/8,w/8,MARK,1.3)


def vision(trace):
    meta=json.loads(str(trace["meta"]))
    ix=meta["patch"]
    row,col=divmod(ix,8)
    frame=trace["frame"]
    token=trace["tokens"]
    a=trace["attn"][meta["block"],:,ix]
    if token.shape!=(7,36,48) or a.shape!=(3,36):
        raise ValueError("Incompatible token trace")
    np.testing.assert_allclose(a.sum(-1),np.ones(3),atol=1.e-6)
    p=Plate(363)
    p.section(8,"a","One exposure becomes 32 patch tokens")
    p.image(2,23,140,70,np.clip(frame,0.,1.))
    for i in range(1,8):
        p.line(2+i*17.5,23,2+i*17.5,93,"white",.45,alpha=.63)
    for i in range(1,4):
        p.line(2,23+i*17.5,142,23+i*17.5,"white",.45,alpha=.63)
    select(p,2,23,140,ix)
    p.note(72,104,"64 × 32 RGB image",8.7,"center")
    p.arrow(147,58,164,58)
    p.image(169,25,66,66,frame[row*8:(row+1)*8,col*8:(col+1)*8])
    p.frame(169,25,66,66,MARK,1.1)
    p.line(202,25,202,91,"white",.57,alpha=.78)
    p.line(169,58,235,58,"white",.57,alpha=.78)
    p.note(202,104,"8 × 8 patch",8.7,"center")
    p.arrow(240,58,256,58)
    # One signed colour scale is used for all the components of this patch.
    xs=trace["components"][:,ix]
    np.testing.assert_allclose(xs.sum(0),token[0,ix],atol=2.e-6)
    v=np.concatenate([xs,token[:1,ix]],0)
    s=signed_scale(v,1.)
    for i,desc in enumerate(("RGB projection","Position","Colour features","Patch token")):
        y=(28,45,62,86)[i]
        p.note(264,y,desc,8.0,weight="bold" if i==3 else "normal")
        p.image(341,y-5,108,10,v[i:i+1],SIGNED,s)
        if i in (1,2):
            p.note(335,y,"+",8.2,"center")
    p.line(341,74,449,74,"#33424c",.65)
    p.note(395,104,"48 channels",8.7,"center")
    p.divider(116)
    p.section(129,"b","Six vision transformer blocks")
    s=signed_scale(token,.997)
    for i in range(7):
        x=2+64.9*i
        p.note(x+28,148,"Input" if i==0 else "Block "+str(i),8.5,"center")
        p.image(x,157,56,37.33,token[i,:32],SIGNED,s)
        p.image(x,196.5,56,4.66,token[i,32:],SIGNED,s)
        if i!=6:
            p.arrow(x+57.3,177,x+63.7,177)
    p.note(2,215,"32 patch rows above, 4 register rows below",8.2)
    p.note(275,215,"Activation",8.1)
    p.key(340,210,100,SIGNED,s,[s.vmin,0,s.vmax],lambda v:f"{v:.1f}" if v!=0 else "0")
    p.divider(236)
    p.section(249,"c","Attention weights for the outlined patch in block 1")
    norm=PowerNorm(.5,vmin=0,vmax=float(max(.05,np.ceil(a.max()*20)/20)),clip=True)
    for i,x in enumerate((2,124,246)):
        p.note(x+54,267,"Head "+str(i+1),9,"center")
        p.image(x,275,108,54,a[i,:32].reshape(4,8),PROB,norm)
        p.frame(x,275,108,54,"#9eaeb2",.4)
        select(p,x,275,108,ix)
        p.image(x,334,108,8,a[i,32:].reshape(1,4),PROB,norm)
        p.frame(x,334,108,8,"#9eaeb2",.4)
        for j in range(1,4):
            p.line(x+27*j,334,x+27*j,342,"white",.7)
        p.note(x+54,353,f"Registers  {100*a[i,32:].sum():.1f}%",8.1,"center")
    p.note(404,264,"Weight",8.5,"center")
    p.image(383,275,9,67,norm.inverse(np.linspace(1.,0.,256)).reshape(-1,1),PROB,norm)
    for v in (0,.25,.5,.75,1.):
        y=342-67*v
        p.line(392,y,396,y)
        p.note(400,y,f"{norm.inverse(v)*100:.1f}%",7.8)
    return p.fig


def temporal(trace):
    """Follow one exposure through the recurrent path with a channel audit."""
    p=Plate(368)
    h=trace["h_src"]
    attn=trace["temporal"]
    t=int(json.loads(str(trace["meta"]))["frame"])
    if h.shape!=(8,96) or attn.shape!=(2,4,4):
        raise ValueError("Incompatible temporal trace")
    np.testing.assert_allclose(attn.sum(-1),np.ones((2,4)),atol=1.e-6)
    p.section(8,"a","From patch features to one observation")
    reduced=trace["reduced"]
    # Transpose for display only. Each column is one raster-ordered patch.
    p.image(2,31,148,37,reduced.T,SIGNED,signed_scale(reduced,1.0))
    p.note(76,22,"32 patches × 8 features",8.5,"center")
    p.note(76,78,"256 values in raster order",8.1,"center")
    p.arrow(156,51,186,51)
    p.note(171,40,"Project",7.8,"center")
    b=trace["h_bu"][-1]
    z=trace["h_dest"][-1]
    u=trace["current"]
    v=trace["delayed"]
    j=int(np.abs(v).argmax())
    vectors=np.vstack((trace["visual"],trace["auxiliary"],b,h[-2],u,v,z,trace["h_in"][-1],h))
    s=signed_scale(vectors,.999)
    def strip(y,vec):
        p.image(283,y-6,166,12,vec[None],SIGNED,s)
    for i,(name,a) in enumerate((("Image",trace["visual"]),("+ Sensor flags",trace["auxiliary"]),
                                 (r"Normalised  $b_t$",b))):
        y=[27,46,72][i]
        p.note(192,y,name,8.5)
        strip(y,a)
    p.line(283,58,449,58)
    p.divider(91)
    p.section(104,"b","A delayed layer output enters the next update")
    p.note(2,123,"Top-layer outputs",8.6)
    p.note(143,123,"96 channels",8.4,"right")
    p.image(26,133,117,105,h[:-1],SIGNED,s)
    for k in range(7):
        p.note(21,140.5+k*15,str(t-7+k),8.3,"right")
        if k:
            p.line(26,133+k*15,143,133+k*15,"white",.65)
    p.frame(26,223,117,15,ACCENT,1.35)
    p.line(144,230.5,157,230.5,ACCENT,1)
    p.line(157,230.5,157,141,ACCENT,1)
    p.arrow(157,141,174,141,ACCENT)
    p.note(365.5,123,"96 channels",8.4,"center")
    for y,name,signal in (
        (141,r"Delayed  $h_{t-1}$",h[-2]),
        (166,r"Current  $\beta_t\odot b_t$",u),
        (186,r"$+\ \alpha_t\odot N(h_{t-1},b_t)$",v),
        (210,r"Rescaled sum  $z_t$",z),
        (232,"Layer 1 output",trace["h_in"][-1]),
        (254,r"Layer 2 output  $h_t$",h[-1])):
        p.note(178,y,name,8.5,colour=ACCENT if y==141 else TEXT)
        strip(y,signal)
    p.line(283,198,449,198)
    p.frame(283+j*166/96-1.6,158,4.9,36,MARK,.9)
    p.frame(26,246.5,117,15,INK,.8)
    p.image(26,246.5,117,15,h[-1:],SIGNED,s)
    p.note(21,254,str(t),8.4,"right","bold")
    p.arrow(174,254,147,254)
    p.note(2,276,f"Channel {j+1} before rescaling   {u[j]:.4f} "+("−" if v[j]<0 else "+")+f" {abs(v[j]):.4f} = {u[j]+v[j]:.4f}",8.5)
    p.note(278,272,"Activation",8)
    p.key(340,266,100,SIGNED,s,[s.vmin,0,s.vmax],lambda x:f"{x:.1f}" if x else "0")
    p.divider(292)
    p.section(305,"c","Temporal attention")
    for i,x in enumerate((2,114)):
        p.note(x+19,320,"Layer "+str(i+1),8.1)
        p.image(x+16,328,82,37,attn[i],PROB,Normalize(0.,1.))
        for r in range(4):
            p.note(x+11,332.625+r*9.25,str(r+1),7.0,"right")
            for c in range(4):
                a=attn[i,r,c]
                p.note(x+26.25+20.5*c,332.625+r*9.25,f"{100*a:.0f}",7.2,"center",
                       colour="white" if a>.51 else INK)
    p.note(225,327,"Rows give heads 1–4.",7.9)
    p.note(225,339,"Columns run from",7.9)
    p.note(225,351,f"step {t-3} to {t}.",7.9)
    p.note(225,363,"Weights in per cent.",7.9)
    p.image(345,313,104,52,np.clip(trace["direct"],0.,1.))
    p.note(397,304,f"Forecast at step {t+1}",8.5,"center",weight="bold")
    return p.fig
