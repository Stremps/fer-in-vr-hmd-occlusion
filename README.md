# Reconhecimento de expressões faciais sob oclusão por HMD

Este repositório gera dez versões de cada imagem do RAF-DB e do AffectNet+ e avalia os checkpoints de sete classes do POSTER++:

```text
Baseline, HMD, Real_Eyes,
VR_Eyes_Anger, VR_Eyes_Disgust, VR_Eyes_Fear,
VR_Eyes_Happiness, VR_Eyes_Neutral, VR_Eyes_Sadness,
VR_Eyes_Surprise
```

A textura `VR_Eyes_<emoção>` muda somente a aparência dos olhos. O rótulo verdadeiro da imagem não muda.

## 1. Preparar o ambiente

Use Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Inicialize o POSTER++:

```bash
git submodule update --init --recursive
```

Coloque os dados nestes caminhos:

```text
dataset/RAF-DB/EmoLabel/list_partition_label.txt
dataset/RAF-DB/Image/aligned/<id>_aligned.jpg

dataset/AffectNet+/human_annotated/validation_set/images/<id>.jpg
dataset/AffectNet+/human_annotated/validation_set/annotations/<id>.json
```

Coloque os pesos nestes caminhos:

```text
external/POSTER_V2/checkpoint/raf-db-model_best.pth
external/POSTER_V2/checkpoint/affectnet-7-model_best.pth
external/POSTER_V2/models/pretrain/ir50.pth
external/POSTER_V2/models/pretrain/mobilefacenet_model_best.pth.tar
```

O QCS só é necessário para os scripts `eval_qcs_*.py` e usa `external/QCS/checkpoint/`.

## 2. Estrutura usada pelos scripts

```text
assets/                              # 14 PNGs de olhos sintéticos
configs/poster_interpretability.json # configuração da análise
data_meta/                           # CSVs e logs de detecção
scripts/generation/
  01_extract_rafdb.py
  01_extract_affectnet.py
  02_audit_studio.py
  03_render_scenarios.py
scripts/evaluation/
  eval_poster_rafdb.py
  eval_poster_affectnet.py
  eval_poster_interpretability.py
  eval_poster_full.py
scripts/utils/poster_interpretability/ # modelo, pareamento e perturbações
scripts/analysis/                    # testes, verificação e figuras
processed_datasets/                  # saída da geração
results/                             # saída da avaliação
```

O `requirements.txt` contém as dependências completas. `requirements_interpretability.txt` é o arquivo original usado pelo fluxo de interpretabilidade.

## 3. Gerar os metadados e o `Baseline`

Execute a geração a partir de `scripts/generation/`, porque os defaults dos scripts são relativos a esse diretório:

```bash
cd scripts/generation

python 01_extract_rafdb.py \
  --input-dir ../../dataset/RAF-DB \
  --output-dir ../../processed_datasets/RAF-DB \
  --meta-dir ../../data_meta \
  --split test \
  --image-type aligned

python 01_extract_affectnet.py \
  --input-dir ../../dataset/AffectNet+ \
  --output-dir ../../processed_datasets/AffectNet \
  --meta-dir ../../data_meta \
  --split val
```

Saídas:

```text
data_meta/landmarks_rafdb_test.csv
data_meta/landmarks_affectnet_val.csv
data_meta/failed_detections_rafdb_test.txt
data_meta/failed_detections_affectnet_val.txt
processed_datasets/RAF-DB/Baseline/test/<classe>/<id>.jpg
processed_datasets/AffectNet/Baseline/val/<classe>/<id>.jpg
```

A extração usa MediaPipe Face Mesh com `static_image_mode=True`, uma face, `refine_landmarks=True` e confiança `0.5`.

A geometria automática usa:

- P234 e P454: distância e inclinação entre as têmporas;
- P168: centro da tarja;
- P468 e P473: centros das pupilas;
- P133–P33 e P263–P362: largura dos olhos.

A tarja usa `1,30 ×` a distância das têmporas na largura e `0,70 ×` na altura. A versão manual calcula o centro pela média dos cliques nas têmporas.

Os CSVs atualmente versionados têm 3.068 registros do RAF-DB e 3.500 do AffectNet+. O RAF-DB tem 2.965 linhas `AUDITED` e 103 `MANUAL_SUCCESS`; o AffectNet+ tem 3.500 linhas `AUDITED`.

## 4. Auditar as imagens com falha

Ainda em `scripts/generation/`:

```bash
python 02_audit_studio.py \
  --meta-dir ../../data_meta \
  --dataset rafdb \
  --split test \
  --only-failures

python 02_audit_studio.py \
  --meta-dir ../../data_meta \
  --dataset affectnet \
  --split val \
  --only-failures
```

Controles da janela:

```text
SPACE  aceita a geometria
C      inicia quatro cliques manuais
S      marca a imagem como IGNORED
Q      salva e sai
```

Na marcação manual: clique esquerdo marca olho não oculto, clique direito marca olho oculto e `O` marca o olho como completamente oculto. A renderização aceita somente `SUCCESS`, `MANUAL_SUCCESS` e `AUDITED`.

## 5. Renderizar HMD, olhos reais e texturas

```bash
python 03_render_scenarios.py \
  --meta-dir ../../data_meta \
  --output-dir ../../processed_datasets \
  --assets-dir ../../assets \
  --dataset rafdb \
  --split test \
  --synthetic-side both \
  --synthetic-emotion all

python 03_render_scenarios.py \
  --meta-dir ../../data_meta \
  --output-dir ../../processed_datasets \
  --assets-dir ../../assets \
  --dataset affectnet \
  --split val \
  --synthetic-side both \
  --synthetic-emotion all

cd ../..
```

Cada condição é salva em:

```text
processed_datasets/<RAF-DB|AffectNet>/<condição>/<test|val>/<classe verdadeira>/<id>.jpg
```

`HMD` é a imagem com o retângulo preto. `Real_Eyes` recoloca os olhos da própria fotografia dentro da tarja. `VR_Eyes_*` aplica os PNGs de `assets/`; se faltar um lado da textura, o script usa o olho real como fallback.

Com todos os IDs, o conjunto esperado é `(3.068 + 3.500) × 10 = 65.680` imagens.

## 6. Validar IDs, classes e condições

Na raiz do projeto, execute o modo de auditoria:

```bash
python -B -m scripts.evaluation.eval_poster_interpretability \
  --out pairing_audit \
  --mode audit \
  --conditions all \
  --base RAF-DB AffectNet+
```

Leia:

```text
results/POSTER_V2/interpretability/runs/pairing_audit/pairing.json
```

Essa auditoria verifica:

- o mesmo ID nas condições selecionadas;
- ausência de IDs duplicados;
- mesma classe em todas as condições;
- correspondência com a partição oficial;
- geometria com status válido;
- condições sem imagens, imagens extras e conflitos de classe.

Para RAF-DB, a partição vem de `list_partition_label.txt`. Para AffectNet+, os JSONs usados pelo indexador devem ter a chave `human-label`.

## 7. Avaliar classificação com POSTER++

```bash
python scripts/evaluation/eval_poster_rafdb.py
python scripts/evaluation/eval_poster_affectnet.py
```

Os scripts usam o checkpoint correspondente a cada base, `ImageFolder`, batch 32, RGB redimensionado para `224×224`, normalização ImageNet e a classe de maior logit.

Mapeamento dos índices de saída:

```text
RAF-DB:    Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral
AffectNet+: Neutral, Happiness, Sadness, Surprise, Fear, Disgust, Anger
```

Saídas:

```text
results/POSTER_V2/RAF-DB/report_<condição>.txt
results/POSTER_V2/RAF-DB/cm_<condição>.png
results/POSTER_V2/AffectNet/report_<condição>.txt
results/POSTER_V2/AffectNet/cm_<condição>.png
```

Os relatórios contêm acurácia, F1 macro, relatório por classe e matriz de confusão. Não há etapa de treinamento neste fluxo.

## 8. Rodar Grad-CAM e perturbações

### Testes

```bash
python -B -m unittest scripts.analysis.test_poster_interpretability
```

### Amostra

```bash
python -B -m scripts.evaluation.eval_poster_interpretability \
  --out amostra_poster \
  --selection stratified \
  --conditions all \
  --predicted-cam \
  --device cpu \
  --threads 6 \
  --batch-size 8

python -B -m scripts.analysis.verify_poster_interpretability amostra_poster
python -B -m scripts.analysis.plot_poster_interpretability --run amostra_poster
```

A seleção `stratified` usa o ID de referência do arquivo de configuração e tenta selecionar um acerto e um erro sob HMD por classe e base. Com os dois splits completos, são até 15 IDs por base e 300 entradas nas dez condições.

Para empacotar uma execução verificada:

```bash
python -B -m scripts.analysis.package_poster_interpretability \
  --runs amostra_poster \
  --publication-run amostra_poster
```

Principais saídas:

```text
results/POSTER_V2/interpretability/runs/amostra_poster/
├── pairing.json
├── effective_config.json
├── run.json
├── predictions.csv
├── gradcam.csv
├── perturbations.csv
├── diagnostics.csv
├── samples/<base>/<id>/<condição>/
└── figures/<base>/<id>.png
```

O Grad-CAM usa o logit da classe verdadeira e a ativação espacial do ramo IR50 antes da fusão. A camada padrão é `ir_back.body3`, com mapa `14×14`; também são aceitas `ir_back.body1` e `ir_back.body2`. O cálculo usa gradientes mesmo com o modelo em `eval()`. `--predicted-cam` salva separadamente o mapa da classe predita em erros.

As perturbações usam as regiões `eyes`, `lower_face`, `hmd_edge` e `control`, com desfoque, mediana RGB local e cinza `(127,127,127)`. A medida é:

```text
drop = logit_original − logit_perturbado
```

Casos sem área suficiente aparecem como `insufficient_visible_area`. A comparação entre Grad-CAM e queda de logit é descritiva; não é uma validação causal.

### Execução completa

```bash
python -B -u -m scripts.evaluation.eval_poster_full \
  --out full \
  --device cpu \
  --threads 4 \
  --batch-size 24 \
  --shard-size 32

python -B -m scripts.analysis.summarize_poster_full --run full
```

Para retomar:

```bash
python -B -u -m scripts.evaluation.eval_poster_full \
  --out full \
  --device cpu \
  --threads 4 \
  --batch-size 24 \
  --shard-size 32 \
  --resume
```

O fluxo completo exige os 3.068 IDs do RAF-DB e os 3.500 do AffectNet+ em todas as dez condições. O consolidador produz `summary.json`, `report.md` e tabelas em `results/POSTER_V2/interpretability/runs/full/complete/`.

## 9. Resultados de referência

Use estes valores para comparar uma execução nova:

| Base | Condição | Acurácia | F1 macro |
|---|---|---:|---:|
| RAF-DB | `Baseline` | 92,21% | 0,8739 |
| RAF-DB | `HMD` | 70,63% | 0,5831 |
| RAF-DB | `Real_Eyes` | 75,07% | 0,6205 |
| AffectNet+ | `Baseline` | 67,43% | 0,6725 |
| AffectNet+ | `HMD` | 45,43% | 0,4247 |
| AffectNet+ | `Real_Eyes` | 50,40% | 0,4826 |

São valores históricos do material do estudo. A Figura 6 usa intensidades definidas manualmente e não deve ser chamada de Grad-CAM medido. Para figuras novas, use os mapas e CSVs de uma execução que passou por `verify_poster_interpretability.py`.

## 10. Saída mínima esperada

A execução da classificação deve produzir `report_*.txt` e `cm_*.png`. A execução de interpretabilidade deve produzir `pairing.json`, `predictions.csv`, `gradcam.csv`, `perturbations.csv` e `verification.json` com `"verified": true`. A execução completa também deve produzir `summary.json` e `report.md`.
