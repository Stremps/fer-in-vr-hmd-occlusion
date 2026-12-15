import matplotlib as m
m.use('Agg')
import matplotlib.pyplot as p,numpy as np,csv
from pathlib import Path
from matplotlib.patches import Rectangle
root=Path(__file__).resolve().parent
ref=root/'dados'
C=['#17365D','#077B85'];D='#102D49';G='#46627A';W='#FFFFFF';L='#DAE5ED'
m.rcParams.update({'font.family':'DejaVu Sans','text.color':D,'hatch.linewidth':.6})
def init(h,bg=W):
 global f,a,H
 H=h;f=p.figure(figsize=(10,H/100),facecolor=bg);a=f.add_axes([0,0,1,1],xlim=(0,1000),ylim=(H,0));a.axis('off')
def text(x,y,s,size=12,b=False,col=D,ha='left'):
 a.text(x,y,s,fontsize=size,fontweight='bold' if b else 'normal',color=col,ha=ha,va='center')
def box(x,y,w,h,col):a.add_patch(Rectangle((x,y),w,h,color=col,lw=0))
def save(s):
 f.savefig(root/'img'/(s+'.png'),dpi=200);p.close(f)
def num(v,n=2):return f'{v:.{n}f}'.replace('.',',').replace('-','−')
def maps(id):
 files=list(ref.glob(''+id+'/*/*.npy'));assert len(files)==10
 return {q.parent.name:np.load(q) for q in files}
conds=['Baseline','HMD','Real_Eyes','VR_Eyes_Surprise']
names=['Original','HMD','Olhos originais','Olhos sintéticos¹']
init(302,D)
text(32,36,'POSTER++     /     REALIDADE VIRTUAL',11,True,'#76DEDD')
text(32,96,'Reinserir os olhos recupera\na expressão facial?',21,True,W)
text(32,166,'6.568 imagens   ·   10 condições   ·   2 bases',14,False,'#D1E4F4')
text(32,214,'Grad-CAM para raiva',13,True,W)
text(32,243,'RAF-DB  /  test_0017',11,False,'#BCD3E7')
text(32,270,'Mesma escala nas três condições.',10,False,'#BCD3E7')
mm=maps('test_0017')
for i,k in enumerate(conds[:3]):
 x=538+148*i;b=f.add_axes([x/1000,86/H,.139,139/H]);b.imshow(mm[k],cmap='magma',vmin=0,vmax=max(r.max() for r in mm.values()),interpolation='bilinear');b.axis('off')
 text(x+69,56,names[i],12,True,W,'center');text(x+69,241,['Raiva','Tristeza','Raiva'][i],12,True,'#82DED9' if i!=1 else '#FFC280','center')
text(755,270,'Classe predita pelo modelo',10,False,'#BCD3E7','center')
save('capa')
rows=list(csv.DictReader(open(root/'dados/classification_metrics.csv',encoding='utf-8-sig')))
def get(base,k):return float(next(r['accuracy_pct']for r in rows if r['base']==base and r['condition']==k))
bases=['RAF-DB','AffectNet+']
init(324)
text(30,33,'Quanto da perda de acurácia foi recuperado?',18,True)
for j,base in enumerate(bases):
 x=30+j*490;v=[get(base,k) for k in conds[:3]]
 text(x,79,base,15,True,C[j]);text(x+440,79,'Queda: '+num(v[0]-v[1])+' p.p.',12,True,G,'right')
 for i in range(3):
  y=125+i*46;text(x,y,names[i],11);box(x+130,y-9,240,18,'#E9F0F5');box(x+130,y-9,2.4*v[i],18,C[j]);text(x+445,y,num(v[i])+'%',12,True,C[j],'right')
 box(x,254,444,48,'#F0F6F9');text(x+14,278,num(100*(v[2]-v[1])/(v[0]-v[1]),1)+'% da perda recuperada',13,True,C[j])
save('recuperacao')
init(397)
text(28,33,'Sete texturas, nenhuma melhora sobre o HMD',18,True)
text(28,66,'Diferença de acurácia em pontos percentuais. Quanto mais à esquerda, maior a perda.',12,False,G)
for j,base in enumerate(bases):
 X=540+425*j;text(X-190,107,base,14,True,C[j],'center')
 for tick in range(-40,1,10):
  x=X+8*tick;box(x,127,1,230,L);text(x,375,num(tick,0),10,False,G,'center')
 for i,(en,pt) in enumerate(zip('Surprise Fear Anger Neutral Sadness Happiness Disgust'.split(),'Surpresa Medo Raiva Neutro Tristeza Alegria Nojo'.split())):
  y=142+33*i;diff=get(base,'VR_Eyes_'+en)-get(base,'HMD');x=X+8*diff
  if not j:text(28,y,pt,12)
  box(x,y-8,X-x,16,C[j]);text(x-6,y,num(diff),10.5,True,C[j],'right')
save('texturas')
init(510)
text(27,32,'Uma região destacada não garante o acerto',18,True)
text(27,64,'Grad-CAM da classe verdadeira • Escala de cor comum às dez condições de cada linha',12,False,G)
for j,id in enumerate(['test_0017','646']):
 mm=maps(id);y=122+182*j
 text(28,y+30,bases[j],14,True,C[j]);text(28,y+58,id,11,False,G);text(28,y+92,'Alvo: '+['raiva','alegria'][j],12,True)
 for i,k in enumerate(conds):
  x=210+198*i;b=f.add_axes([x/1000,1-(y+134)/H,.134,134/H]);b.imshow(mm[k],cmap='magma',vmin=0,vmax=max(r.max() for r in mm.values()),interpolation='bilinear');b.axis('off')
  if not j:text(x+67,100,names[i],12,True,D,'center')
  v=[['Raiva','Tristeza','Raiva','Surpresa'],['Neutro']*3+['Medo']][j][i]
  text(x+67,y+153,v,12,v=='Raiva',C[1] if v=='Raiva' else D,'center')
text(28,490,'Abaixo de cada mapa: predição. ¹ Textura de surpresa. Tons claros indicam maior intensidade positiva.',11,False,G)
save('gradcam')
