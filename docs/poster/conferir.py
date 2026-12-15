"""Confere matrizes e métricas; opcionalmente compara uma execução completa."""
from pathlib import Path
import csv, sys, math, json
from collections import defaultdict
ref = Path(__file__).resolve().parent / 'dados'
def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)

def check(folder):
    cells = defaultdict(dict)
    for r in read(folder/'confusion_matrices.csv'):
        matrix = cells[r['base'], r['condition']]
        key = r['true_class'], r['predicted_class']
        if key in matrix or int(r['count']) < 0:
            raise ValueError(r)
        matrix[key] = int(r['count'])
    results = {}
    for r in read(folder/'classification_metrics.csv'):
        key = r['base'], r['condition']
        m = cells[key]
        classes = {i for i,j in m}
        n = sum(m.values())
        if key in results or len(classes)!=7 or len(m)!=49 or n!=int(r['n']):
            raise ValueError(key)
        acc = 100*sum(m[i,i] for i in classes)/n
        f1 = sum(2*m[i,i]/max(1,sum(m[i,j]+m[j,i] for j in classes)) for i in classes)/7
        if abs(acc-float(r['accuracy_pct']))>1e-7 or abs(f1-float(r['macro_f1']))>1e-7:
            raise ValueError(f'Métricas inconsistentes: {key}')
        results[key] = acc,f1
    if set(results)!=set(cells) or len(results)!=20 or sum(sum(m.values()) for m in cells.values())!=65680:
        raise ValueError('Cobertura inesperada')
    return results

reference=check(ref)
print('Referência: 20 matrizes, 65.680 entradas. Acurácia e F1 macro conferidos.')
for base in ['RAF-DB','AffectNet+']:
    a,h,e=[reference[base,k][0] for k in ('Baseline','HMD','Real_Eyes')]
    print(f'{base}: perda {a-h:.2f} p.p.; recuperação {100*(e-h)/(a-h):.1f}%')
if len(sys.argv)>1:
    complete=Path(sys.argv[1])
    folder=complete/'tables'
    new=check(folder)
    if new.keys()!=reference.keys(): raise ValueError('Condições diferentes')
    for k in sorted(new):
        print(*k, 'Δ acurácia (p.p.) / Δ F1:',*(f'{v-w:+.6f}' for v,w in zip(new[k],reference[k])))
    pairs=defaultdict(dict)
    for r in read(folder/'predictions.csv'):
        if r['condition'] not in ('HMD','Real_Eyes'): continue
        p=pairs[r['base'],r['id']]
        if r['condition'] in p or r['correct'] not in ('True','False'): raise ValueError('Par inválido')
        p[r['condition']]=r['correct']=='True'
    for base,n in [('RAF-DB',3068),('AffectNet+',3500)]:
        data=[(v['HMD'],v['Real_Eyes']) for (b,_),v in pairs.items() if b==base]
        if len(data)!=n:raise ValueError('IDs incompletos')
        print(base,'correções:',data.count((False,True)),'novos erros:',data.count((True,False)))
