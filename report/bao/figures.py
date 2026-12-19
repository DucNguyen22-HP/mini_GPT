"""Build vector figures with Python, matplotlib and the supplied run directory."""
import json
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).parent
runs = Path(sys.argv[1])
def log(rel):
    return [json.loads(l) for l in (runs / rel).read_text(encoding="utf-8").splitlines()]
mpl.rcParams.update({"font.size":8, "axes.spines.top":False, "axes.spines.right":False,
                     "pdf.fonttype":42, "axes.linewidth":.55, "lines.linewidth":1.25,
                     "xtick.major.size":2, "ytick.major.size":2})
pal=["#566580","#B35C1A","#60478A","#AA3D60","#167E80","#173E6A"]
def end(name,xlabel,ylabel,cols):
    ax.grid(axis="y",color="#dce3e8",lw=.5)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False,ncol=cols,fontsize=7,handlelength=1.5,columnspacing=.9)
    fig.savefig(out/(name+".pdf"),bbox_inches="tight",pad_inches=.03)
    plt.close(fig)

fig,ax=plt.subplots(figsize=(3.3,2.15))
for j,tag in enumerate(["lstm","xs","s","m","l","xl"]):
    run = ("gpt_" if j else "") + tag + "_s42"
    points = [r for r in log(f"xl_v2/rebuild_xl/{run}/train/metrics.jsonl") if r["step"]<=5000 and "val_loss" in r]
    ax.plot([r["step"] for r in points],[r["val_loss"] for r in points],["--","-.",":","-","--","-"][j],color=pal[j], marker="s^vDoP"[j],ms=2.9,label=tag.upper())
    print(tag, len(points), points[-1]["val_loss"])
ax.set_xticks([500,1500,2500,3500,4500])
ax.set_ylim(4,7.5)
end("validation","Bước cập nhật","NLL xác thực (nat/token)",3)
fig,ax=plt.subplots(figsize=(3.3,2.15))
rows=log("gpt_deep_27m/metrics_pretrain.jsonl")
x=[r["step"]/1000 for r in rows]
y=[r["train_loss"] for r in rows]
ax.plot(x[4:],[sum(y[i-4:i+1])/5 for i in range(4,len(y))],color=pal[4],label="Huấn luyện")
v=[r for r in rows if "val_loss" in r]
ax.plot([r["step"]/1000 for r in v],[r["val_loss"] for r in v],color=pal[1],marker="o",ms=2.5,label="Xác thực")
ax.set_yscale("log")
ax.set_yticks([2.8,3.2,3.6,4,5,6],["2,8","3,2","3,6","4,0","5,0","6,0"])
ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlim(0,30.5)
end("deep_loss","Bước cập nhật (nghìn)","NLL (nat/token)",1)
fig,ax=plt.subplots(figsize=(3.3,1.95))
for j,key in enumerate(["final_two_stage/sft_zero","gpt_deep_27m"]):
    rows=log(key+"/sft_metrics.jsonl")
    ax.plot([r["epoch"] for r in rows],[r["val_ppl"] for r in rows],["-","--"][j],marker="oD"[j],ms=3.5,color=pal[1+j*3],label=["Replay 0%","Replay 18%"][j])
ax.set_xticks([0,1,2,3])
end("qa","Số lượt học tập hỏi đáp","PPL xác thực QA",1)
fig,ax=plt.subplots(figsize=(3.3,2.65))
ax.set(xlim=(0,1),ylim=(0,1))
ax.axis("off")
from matplotlib.patches import FancyBboxPatch
def box(x,y,w,h,txt,color="#153B5D",bg="#EFF4F8",bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.005,rounding_size=0.014",lw=.7,edgecolor=color,facecolor=bg))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",color=color,weight="bold" if bold else "normal",fontsize=7.8)
def arrow(x,y,x2,y2):
    ax.annotate("",(x2,y2),(x,y),arrowprops={"arrowstyle":"->","lw":.85,"color":"#153B5D","shrinkA":0,"shrinkB":0})
box(.04,.86,.8,.12,"BPE  •  16.384 ID  →  Nhúng E",bold=True)
box(.04,.59,.8,.16,"Chuẩn hóa → Chú ý nhân quả\nRoPE trên Q, K → Cộng dư","#106A6B","#EFF9F7")
box(.04,.33,.8,.16,"Chuẩn hóa → FFN với GELU\nd → 4d → d → Cộng dư","#106A6B","#EFF9F7")
box(.04,.06,.8,.16,"Chuẩn hóa cuối → Chiếu bằng Eᵀ\nPhân phối token kế tiếp",bold=True)
for a,b in [(.855,.755),(.585,.495),(.325,.225)]: arrow(.44,a,.44,b)
ax.plot([.85,.89,.89,.85],[.75,.75,.33,.33],lw=.8,color="#106A6B")
ax.text(.947,.54,"L lần",rotation=90,va="center",ha="center",color="#106A6B",weight="bold")
fig.savefig(out/"architecture.pdf",bbox_inches="tight",pad_inches=.01)
