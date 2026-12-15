import matplotlib as m
m.use('Agg')
import matplotlib.pyplot as p,numpy as np,csv
from pathlib import Path
from matplotlib.patches import Rectangle
root=Path(__file__).resolve().parent
ref=root/'dados'
from matplotlib.font_manager import FontProperties
C=['#043863','#055685'];D=C[0];G='#707070';W='#FFFFFF';L='#BFCED5';B='#2AB2F3'
normal=FontProperties(fname=root/'fontes/Poppins_400Regular.ttf')
medium=FontProperties(fname=root/'fontes/Poppins-Medium.ttf')
def init(h,bg=W):
 global f,a,H
 H=h;f=p.figure(figsize=(10,H/100),facecolor=bg);a=f.add_axes([0,0,1,1],xlim=(0,1000),ylim=(H,0));a.axis('off')
def text(x,y,s,size=12,b=False,col=D,ha='left'):
 a.text(x,y,s,fontsize=size,fontproperties=(medium if b else normal).copy(),color=col,ha=ha,va='center')
def box(x,y,w,h,col):a.add_patch(Rectangle((x,y),w,h,color=col,lw=0))
def save(s):
 f.savefig(root/'img'/(s+'.png'),dpi=200);p.close(f)
def num(v,n=2):return f'{v:.{n}f}'.replace('.',',').replace('-','−')
def maps(id):
 files=list(ref.glob(''+id+'/*/*.npy'));assert len(files)==10
 return {q.parent.name:np.load(q) for q in files}
conds=['Baseline','HMD','Real_Eyes','VR_Eyes_Surprise']
names=['Original','HMD','Olhos originais','Olhos sintéticos¹']
rows=list(csv.DictReader(open(root/'dados/classification_metrics.csv',encoding='utf-8-sig')))
def get(base,k):return float(next(r['accuracy_pct']for r in rows if r['base']==base and r['condition']==k))
bases=['RAF-DB','AffectNet+']
bases=['RAF-DB','AffectNet+']
init(265)
for j,base in enumerate(bases):
 x=30+j*490
 text(x,34,base,17,True)
 for i,k in enumerate(conds[:3]):
  y=86+51*i;v=get(base,k)
  text(x,y,names[i],11.5)
  box(x+128,y-8,238,16,'#EFF5F8');box(x+128,y-8,2.38*v,16,[D,L,B][i])
  text(x+438,y,num(v)+'%',12,True,D,'right')
 text(x,235,'Acurácia  ·  escala de 0 a 100%',10,False,G)
box(500,20,1,222,L)
save('recuperacao')
init(384)
text(28,34,'Variação da acurácia em relação ao HMD (p.p.)',16,True)
for j,base in enumerate(bases):
 X=539+420*j;text(X-182,78,base,13,True,D,'center')
 for tick in range(-40,1,10):
  x=X+8*tick;box(x,104,1,236,L);text(x,357,num(tick,0),10,False,G,'center')
 for i,(en,pt) in enumerate(zip('Surprise Fear Anger Neutral Sadness Happiness Disgust'.split(),'Surpresa Medo Raiva Neutro Tristeza Alegria Nojo'.split())):
  y=117+35*i;diff=get(base,'VR_Eyes_'+en)-get(base,'HMD');x=X+8*diff
  if not j:text(28,y,pt,12)
  box(x,y-2,X-x,4,B);a.scatter(x,y,s=27,c=D)
  text(x-10,y,num(diff),10.8,True,D,'right')
save('texturas')
init(443)
for j,id in enumerate(['test_0017','646']):
 mm=maps(id);y=57+195*j
 text(29,y+33,bases[j],14,True);text(29,y+63,id,10,False,G)
 text(29,y+103,'Alvo: '+['raiva','alegria'][j],11,True)
 for i,k in enumerate(conds):
  x=210+198*i;b=f.add_axes([x/1000,1-(y+140)/H,.14,140/H]);b.imshow(mm[k],cmap='magma',vmin=0,vmax=max(r.max() for r in mm.values()),interpolation='bilinear');b.axis('off')
  if not j:text(x+70,28,['Original','HMD','Olhos originais','Textura de surpresa'][i],11.5,True,D,'center')
  v=[['Raiva','Tristeza','Raiva','Surpresa'],['Neutro']*3+['Medo']][j][i]
  text(x+70,y+163,v,11.5,True,D,'center')
save('gradcam')
init(238,D)
text(40,47,'POSTER++   /   RAF-DB e AffectNet+',16,True,'#8BDAFF')
text(39,112,'Reconhecimento de expressões',32,True,W)
text(39,170,'faciais sob oclusão por HMD',32,True,W)
box(0,232,1000,6,B)
save('capa')
