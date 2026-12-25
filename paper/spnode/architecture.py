"""Draw the thermal schematic and network at their final print widths. One drawing unit equals one point.

The connectivity follows th/model.py and spnode/tes.cpp. Small circles in
dense layers are representative. The width labels, not circle counts, are exact.
"""
from pathlib import Path
from itertools import product
from collections import Counter
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches, rc_context
from matplotlib.collections import LineCollection
import numpy as np

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 495, 286
INK, EDGE = "#171C22", "#333D45"
TEAL, MINT, LT = "#165A8B", "#ADCFE7", "#F4F8FC"
BLUE, SKY, ICE = "#50616C", "#C9D0D5", "#F0F1F3"
GRAY, RULE = "#7493A3", "#B3C9D3"
WHITE = "#FFFFFF"
TYPE, NAME = 8.1, 8.6
STYLE = {
    "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
    "text.color": INK, "mathtext.fontset": "dejavusans",
    "svg.fonttype": "none", "svg.hashsalt": "sp-node-figure-2",
    "pdf.fonttype": 42, "pdf.use14corefonts": False,
    "lines.solid_capstyle": "round", "patch.linewidth": .8
}


class Schematic:
    def __init__(self,w=WIDTH,h=HEIGHT,y0=17):
        self.fig = plt.figure(figsize=(w / 72, h / 72), dpi=144, facecolor=WHITE)
        self.ax = self.fig.add_axes((0, 0, 1, 1), xlim=(0, w), ylim=(y0+h, y0))
        self.ax.set_axis_off()
        self.number = Counter()
        self.part("system")

    def part(self, name):
        self.name = name

    def tag(self, a):
        self.number[self.name] += 1
        a.set_gid(self.name + "-" + str(self.number[self.name]))
        return a

    def label(self, x, y, s, size=TYPE, weight="normal", ha="center", color=INK):
        self.tag(self.ax.text(x, y, s, va="center", ha=ha, fontsize=size, color=color,
                              weight=weight, clip_on=False, zorder=9))

    def stroke(self, *pts, c=EDGE, lw=.86, ls="-", level=2):
        x, y = zip(*pts)
        self.tag(self.ax.plot(x, y, lw=lw, c=c, ls=ls, zorder=level, clip_on=False)[0])

    def arrow(self, *pts, c=EDGE, lw=.94, ls="-", head=3.6):
        a, b = np.array(pts[-2], float), np.array(pts[-1], float)
        d = (b-a) / np.linalg.norm(b-a)
        normal = np.array([-d[1], d[0]]) * head * .51
        self.stroke(*pts[:-1], b-head*.76*d, c=c, lw=lw, ls=ls)
        self.tag(self.ax.add_patch(patches.Polygon(
            [b, b-d*head+normal, b-d*head-normal], closed=True, facecolor=c,
            edgecolor=c, linewidth=.22, joinstyle="round", zorder=4)))

    def circle(self, x, y, r, fill=WHITE, edge=EDGE, lw=.8):
        self.tag(self.ax.add_patch(patches.Circle((x,y),r,fc=fill,ec=edge,lw=lw,zorder=5)))

    def dot(self, x, y, c=EDGE):
        self.circle(x,y,1.55,c,c,0)

    def bar(self, x, y, w, h, fill, edge=EDGE, lw=.62):
        self.tag(self.ax.add_patch(patches.Rectangle((x-w/2, y-h/2), w,h,fc=fill,
                                                      ec=edge,lw=lw,zorder=4)))

    def tensor(self, x, y, cols, rows, dx, dy, fills, edge, byrow=False):
        # Position labels and borders outside the grid. No activation values are encoded.
        for i in range(rows):
            for j in range(cols):
                col=fills[(i if byrow else j) % len(fills)]
                self.bar(x+(j-(cols-1)/2)*dx,y+(i-(rows-1)/2)*dy,dx,dy,col,WHITE,.48)
        self.bar(x,y,cols*dx,rows*dy,'none',edge,.65)

    def op(self, x,y,kind, r=5.8, c=EDGE, fill=WHITE):
        self.circle(x,y,r,fill,c,1.)
        if kind=="+":
            self.stroke((x-r*.54,y),(x+r*.54,y),c=c,lw=1,level=8)
            self.stroke((x,y-r*.54),(x,y+r*.54),c=c,lw=1,level=8)
        else:
            self.label(x,y+.08,kind,8.1,"bold",color=c)

    def neurons(self, x, ys, r=2.7, fill=MINT, edge=TEAL):
        for y in ys:
            self.circle(x,y,r,fill,edge,.78)

    def synapses(self, x, ys, X, Y, color=GRAY, lw=.37):
        edges=[((x,a),(X,b)) for a,b in product(ys,Y)]
        self.tag(self.ax.add_collection(LineCollection(edges, colors=color,
                                                         linewidths=lw, zorder=1)))

    def export(self, folder, name):
        folder.mkdir(exist_ok=True, parents=True)
        self.fig.savefig(folder/(name+".pdf"),metadata={"Title":name, "CreationDate":None})
        self.fig.savefig(folder/(name+".png"),dpi=600)
        self.fig.savefig(folder/(name+".tiff"),dpi=600,pil_kwargs={"compression":"tiff_lzw"})
        self.fig.savefig(folder/(name+".svg"),metadata={"Date":None})
        path = folder/(name+".svg")
        data=path.read_text(encoding="utf8")
        # Avoid a remote DTD. All text and shapes are embedded as local SVG elements.
        data=re.sub(r'<!DOCTYPE[^>]*>\s*', '', data)
        # Matplotlib emits CSS px in its 1-unit == 1-point viewBox. A unitless
        # presentation attribute preserves this same rendering for SVG readers.
        data=re.sub(r'<(text|tspan)([^>]*?)style="([^"]*?)font-size: ([\d.]+)px; ?',
                    r'<\1\2font-size="\4" style="\3', data)
        path.write_text(data,encoding="utf8")
        plt.close(self.fig)


def network(d):
    d.part("block-input")
    d.tensor(18,88,7,10,4.0,4.15,[ICE,ICE,SKY,SKY,"#99BCD9",SKY,SKY],BLUE)
    d.label(18,58,"工况输入",NAME)
    d.label(18,118,"10 × 7",NAME)
    d.stroke((32,88),(43,88))
    d.dot(43,88)
    d.arrow((43,88),(43,48),(73,48))
    d.tensor(94,48,7,1,5.6,9.6,[SKY,ICE],BLUE)
    d.label(94,34,"当前特征",NAME)
    d.label(94,62,"7")
    d.arrow((114,48),(154,48),(154,81))
    d.op(154,88,"C",6.3)
    d.arrow((161,88),(172,88))

    d.part("memory-drive")
    d.arrow((43,88),(43,115),(55,115))
    ys=[101.5,110.5,119.5,128.5]
    hs=[97,104.2,111.4,118.6,125.8,133]
    d.synapses(58,ys,80,hs,color="#8C999E")
    d.synapses(80,hs,102,ys,color="#8C999E")
    d.neurons(58,ys,2.5,SKY,BLUE)
    d.neurons(80,hs,2.5)
    d.neurons(102,ys,2.5,MINT,TEAL)
    d.label(80,75.4,"残差映射",NAME)
    d.arrow((58,98.5),(58,86),(112,86),(112,109),lw=.78)
    d.stroke((102,115),(107,115),lw=.85)
    d.op(112,115,"+",5.0)
    d.arrow((117.5,115),(125.5,115),c=TEAL)
    for x,t in [(58,"4"),(80,"16"),(102,"4")]:
        d.label(x,143,t)
    d.part("memory-difference")
    d.tensor(136,115,3,4,6.3,7.2,["#639CC4",MINT,LT],TEAL)
    d.label(130,75.4,"三档记忆",NAME)
    d.part("previous-memory")
    d.arrow((144.3,100.4),(144.3,82.5),(115.8,82.5),(115.8,106),(126,106),
            c=TEAL, lw=.77, ls=(0,(2.6,1.8)),head=3)
    d.label(130.3,91.5,r"$M_{k\!-\!1}$",10.6)
    d.part("history-output")
    d.arrow((146,115),(154,115),(154,95),c=TEAL)
    d.label(150,128.5,"12",ha="left")
    d.stroke((43,115),(43,161),(54,161),lw=.82)
    d.dot(43,115)
    d.label(92,161,r"时间常数   4 → 12")
    d.arrow((130,161),(136,161),(136,130.5),lw=.82)

    d.part("shared-trunk")
    trunk=[55,64,73,82,94,103,112,121]
    inp=[56,65,75,88,99,110,121]
    d.synapses(181,inp,210,trunk,color="#B7BFC5",lw=.35)
    d.synapses(210,trunk,244,trunk,color="#99B7CA",lw=.38)
    d.tensor(177,88,1,19,9,3.84,[SKY]*7+[MINT]*12,BLUE,byrow=True)
    d.stroke((172.5,78.4),(181.5,78.4),c=EDGE,lw=.67,level=7)
    for x in (210,244):
        d.neurons(x,trunk,3.36,LT,TEAL)
        for y in (86.6,88.6,90.6):
            d.circle(x,y,.53,TEAL,TEAL,0)
    for x,s in [(177,"19"),(210,"48"),(244,"48")]:
        d.label(x,135,s,NAME)
    for x in (210,244):d.label(x,148,"tanh")
    d.label(212,164,"共享全连接层",NAME,"bold")
    d.part("coolant-skip")
    d.label(210,24.5,"冷却液斜率   1 → 48")
    d.op(210,40,"+",5.2,c=TEAL)
    d.arrow((210,31),(210,34.4),c=TEAL,lw=.9,head=2.7)
    d.arrow((210,45.4),(210,51),c=TEAL,lw=.94,head=3.1)

    d.part("head-fork")
    d.stroke((248,88),(264,88),c=TEAL,lw=1.25)
    d.dot(264,88,TEAL)
    d.label(300,24.5,"SiLU",NAME,"bold")
    for idx,(cy,nh,no,lab) in enumerate([(45,16,6,"内部热导"),(88,16,8,"边界热导"),(131,32,8,"损耗系数")]):
        d.part(("internal","boundary","loss")[idx]+"-head")
        layer=np.linspace(cy-10,cy+10,5 if idx==2 else 4)
        out=np.linspace(cy-7.6,cy+7.6,3 if idx==0 else 4)
        d.arrow((264,88),(264,cy),(281.5,cy),c=TEAL,lw=1.04)
        d.synapses(285,layer,314,out,color="#7D9EB4",lw=.5)
        d.neurons(285,layer,2.28,MINT,TEAL)
        d.neurons(314,out,2.15,LT,TEAL)
        d.label(285,cy+18,str(nh))
        d.label(314,cy+18,str(no))
        if idx==2:
            d.arrow((317,cy),(330,cy),c=TEAL)
            d.op(336,cy,"+",5.15,TEAL)
            d.arrow((342,cy),(349,cy),c=TEAL)
        else:
            d.arrow((317,cy),(349,cy),c=TEAL)
        d.tensor(368,cy,no,1,35/no,8.4,[MINT,LT],TEAL)
        d.label(368,cy-12,lab,NAME)
        d.stroke((386,cy),(399,cy),c=TEAL,lw=1.05)
    d.part("loss-skip")
    d.label(336,164,"电功率旁路   1 → 8")
    d.arrow((336,156.5),(336,137),c=TEAL)
    d.part("temperature-graph")
    d.stroke((399,45),(399,131),c=TEAL,lw=1.05)
    d.dot(399,88,TEAL)
    d.arrow((399,88),(414,88),c=TEAL,lw=1.2)
    d.label(451,24.5,"四节点热路",NAME,"bold")
    d.label(451,39,"相对热容 C",NAME)
    d.arrow((451,45.5),(451,55),head=3.05)
    points=[(424,88),(451,65),(478,88),(451,111)]
    for i,p in enumerate(points):
        for q in points[:i]:
            shift = np.subtract(q,p) * (9.35 / np.linalg.norm(np.subtract(q,p)))
            d.stroke(p+shift, q-shift, c=TEAL,lw=1.0)
    for (x,y),symbol in zip(points,"磁绕轭齿"):
        d.circle(x,y,9.3,{"磁":"#BAD4EB","绕":"#F0C89F"}.get(symbol,"#DFE3E6"),INK,.82)
        d.label(x,y,symbol,NAME)
    # A single shared propagator joins learned coefficients and the three state paths.
    d.part("augmented-exponential")
    d.arrow((451,120.5),(451,161),c=TEAL,lw=1.36)
    d.label(451,191,"增广矩阵")
    d.tensor(451,172.5,5,5,5.4,4.1,[LT,LT,LT,LT,MINT],TEAL)
    d.stroke((437.5,178.65),(464.5,178.65),c=TEAL,lw=.74,level=7)
    d.stroke((459.1,162.25),(459.1,182.75),c=TEAL,lw=.74,level=7)
    d.label(413,164,r"$A_k,\ \mathbf{b}_k$",10.7)
    d.arrow((437,172.5),(423,172.5),(423,185),(379,185),lw=1.28,c=TEAL)
    d.label(339,185,"矩阵指数  5 × 5",NAME)
    d.arrow((300,185),(255,185),lw=1.28,c=TEAL)
    d.label(234,185,r"$\Phi_k,\;\mathbf{q}_k$",11.2)
    d.arrow((213,185),(153,185),(153,198),lw=1.28,c=TEAL)

    d.part("initial-regression")
    # X is computed from a single time sample and w0, independently of the complete block.
    d.label(46,183,"初温估计",NAME,"bold")
    d.label(46,198,"起点工况与绕组温度")
    d.arrow((15,205),(15,218),c=BLUE)
    iy=np.linspace(222,278,8)
    oy=[227,236,245,278]
    d.synapses(15,iy,49,oy,color="#95A4AD",lw=.44)
    d.neurons(15,iy,2.7,SKY,BLUE)
    d.neurons(49,oy[:3],3.0,ICE,BLUE)
    d.neurons(49,oy[3:],3.0,MINT,TEAL)
    d.label(15,292,"X  (8)")
    d.label(49,292,"3 + 1")
    d.arrow((52.5,236),(65,236))
    d.label(75,236,r"$\mathbf{x}_0$",11.1)
    d.arrow((52.5,278),(65,278),c=TEAL)
    d.label(75,278,r"$\mathbf{z}_0$",11.1)
    d.stroke((85,236),(96,236))
    d.dot(96,236)
    d.arrow((96,236),(96,212),(114,212),c=BLUE)
    d.arrow((96,236),(96,248),(114,248))
    d.arrow((85,278),(96,278),(96,284),(114,284),c=TEAL)

    d.part("shared-transition")
    for x,h in ((115,4),(191,-4)):
        d.stroke((x+h,199),(x,199),(x,298),(x+h,298),c=INK,lw=.8)
    for y in (230,266):
        d.stroke((121,y),(185,y),c="#B9D7D3",lw=.61)
    d.label(153,207,"开环传播",NAME)
    d.label(153,220,r"$\Phi_k \mathbf{o}_{k-1}+\mathbf{q}_k$",10.75)
    d.label(153,242,"状态预测",NAME)
    d.label(153,255,r"$\Phi_k\mathbf{x}_{k-1}+\mathbf{q}_k$",10.75)
    d.label(153,278,"齐次传播",NAME)
    d.label(153,291,r"$\Phi_k\mathbf{z}_{k-1}$",10.75)
    d.part("open-recursion")
    d.arrow((191.5,212),(229,212),c=BLUE,lw=1.03)
    d.label(250,212,r"$o_k,\;m_k$",11.1)
    d.arrow((271,212),(411,212),(411,237.9),c=BLUE,lw=1.08)
    d.label(337,203,"开环温度与初值响应")
    d.part("kalman-posterior")
    d.arrow((191.5,248),(205,248))
    d.label(228,248,"绕组校正",NAME)
    d.label(228,229,"右端测温")
    d.arrow((228,235),(228,242),head=3.4)
    d.label(228,262,r"$P_0,\ Q,\ R$",10.6)
    d.arrow((250,248),(263,248))
    d.tensor(277,248,4,1,6.5,10,[MINT,SKY,SKY,SKY],BLUE)
    d.label(277,263,r"$\mathbf{x}_k$",10.9)
    d.arrow((280,242.6),(280,229),(295,229),c=BLUE)
    d.label(300,229,"轭、齿、绕组后验",ha="left")
    d.arrow((291,248),(315,248),c=TEAL)
    d.label(303,259,"磁体")
    d.part("offset-recursion")
    d.arrow((191.5,284),(214,284),c=TEAL)
    d.label(228,284,r"$U_k$",11.1)
    d.arrow((228,269),(228,276),lw=.76,head=3.1)
    d.arrow((242,284),(264,284),c=TEAL)
    d.label(277,284,r"$\mathbf{z}_k$",11.1)
    d.arrow((289,284),(322,284),(322,255),c=TEAL)
    d.label(304,296,"磁体分量")
    d.op(322,248,"+",6.25,c=TEAL)
    d.part("output-voltage")
    d.arrow((329,248),(341,248),c=TEAL,lw=1.2)
    d.label(351,248,r"$s_k$",11.2)
    d.stroke((360,248),(370,248),c=TEAL,lw=1.2)
    d.dot(370,248,TEAL)
    d.arrow((370,248),(401,248),c=TEAL,lw=1.2)
    d.arrow((370,248),(370,270))
    d.label(370,279,"电压残差",NAME)
    d.label(370,296,"电气量、绕组测温")
    d.arrow((391,279),(401,279))
    d.label(411,279,r"$E_k$",11.2)
    d.arrow((411,270),(411,258.1))
    d.op(411,248,"Σ",9.1,c=TEAL,fill=LT)
    d.label(388,235,"融合",NAME)
    d.arrow((421,248),(438,248),c=TEAL,lw=1.22)
    d.label(466,237,"磁体温度",NAME,"bold")
    d.label(466,255,r"$\widehat T_{pm,k}$",12.8)


def thermal(d):
    """A schematic radial section, without geometric or machine-specific dimensions."""
    centre=(45,187)
    iron='#DFE3E6'
    rotor='#BEC6CB'
    magnet='#BAD4EB'
    copper='#F0C89F'
    border='#48545C'
    d.part('machine-sector')
    def ring(r1,r2,start,stop,fill,edge=border,lw=.66):
        sector=patches.Wedge(centre,r2,start,stop,width=r2-r1,fc=fill,ec=edge,lw=lw,zorder=1)
        d.tag(d.ax.add_patch(sector))
    # Schematic sector on the negative y axis in drawing coordinates.
    ring(86,104,-108,-72,rotor)
    for a,b in [(-107,-91.5),(-88.5,-73)]:
        ring(104,115,a,b,magnet,BLUE,.75)
    ring(163,176,-104,-76,iron)
    for a in [-101.2,-95.6,-90,-84.4,-78.8]:
        ring(121,163,a-1.12,a+1.12,iron)
        ring(120,125,a-2.29,a+2.29,iron)
    for a in [-98.4,-92.8,-87.2,-81.6]:
        ring(127,161,a-1.49,a+1.49,copper,'#9D5A2A',.57)
        for r in np.arange(130,161,4.1):
            for da in [-.65,.65]:
                theta=np.deg2rad(a+da)
                d.circle(45+r*np.cos(theta),187+r*np.sin(theta),1.07,'#FDF8F2','#A16538',.4)
    d.part('physical-labels')
    for x,y,v,s in [(67,19,17,'定子轭'),(65,39,34,'绕组'),(58,59,52,'定子齿'),
                    (63,71,69,'气隙'),(58,79,86,'永磁体'),(60,96,103,'转子铁芯')]:
        d.stroke((x,y),(83,v),(91,v),c=WHITE,lw=1.85,level=5)
        d.stroke((x,y),(83,v),(91,v),c=INK,lw=.57,level=6)
        d.circle(x,y,1.1,INK,INK,0)
        d.label(94,v,s,8.1,ha='left')
    # The two rails are complementary boundary nodes, not extra dynamic states.
    d.part('thermal-boundaries')
    for y,ly,label in [(14,6,'环境'),(106,114,'冷却液')]:
        d.stroke((132,y),(232,y),lw=1,c=INK)
        d.label(182,ly,label,8.2)
    pts=[(158,37),(206,37),(206,83),(158,83)]
    for (x,y),off in zip(pts,[-22,22,-14,14]):
        for level in (14,106):
            if abs(y-level)<30:
                d.stroke((x,y+np.sign(level-y)*9.88),(x,level),ls=(0,(2.7,1.65)),lw=.77,c=BLUE)
                d.dot(x,level,BLUE)
            else:
                delta=np.array((off,np.sign(level-y)*15))
                d.stroke(np.array((x,y))+delta*9.85/np.linalg.norm(delta), (x+off,y+np.sign(level-y)*15),(x+off,level),ls=(0,(2.7,1.65)),lw=.77,c=BLUE)
                d.dot(x+off,level,BLUE)
    d.part('thermal-nodes')
    for i,p in enumerate(pts):
        for q in pts[:i]:
            delta=np.subtract(q,p)*(9.84/np.linalg.norm(np.subtract(q,p)))
            d.stroke(p+delta,q-delta,c=WHITE,lw=2.48,level=3)
            d.stroke(p+delta,q-delta,c=INK,lw=.85,level=3)
    for (x,y),fill,txt in zip(pts,[iron,copper,iron,magnet],['轭','绕','齿','磁']):
        d.circle(x,y,9.8,fill,INK,.81)
        d.label(x,y,txt,8.5)
        s=1 if x>180 else -1
        d.arrow((x+s*24,y),(x+s*10.6,y),c='#B34B19',lw=1,head=4)


@rc_context(STYLE)
def draw(folder=HERE/"figures"):
    d=Schematic()
    network(d)
    d.export(folder,"system")
    section=Schematic(236.25,121,0)
    thermal(section)
    section.export(folder,"thermal")


if __name__=="__main__":
    draw()
