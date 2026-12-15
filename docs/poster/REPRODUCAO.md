# Reproduzir o experimento

Este guia pressupõe o **repositório de pesquisa completo**, não apenas esta documentação. Use Bash a partir da raiz. Para ver os dois casos do artigo, faça as etapas 1 a 6 e o teste rápido da etapa 8. Para comparar as duas bases inteiras, siga até a etapa 9.

### 1. Preparar o ambiente

Use Python 3.11, Git e um ambiente gráfico para a auditoria manual. Obtenha as bases e os pesos com os respectivos responsáveis, respeitando os termos de uso. Para localizar as fontes, consulte [RAF-DB](http://www.whdeng.cn/raf/model1.html), [AffectNet](https://mohammadmahoor.com/affectnet/) e [POSTER++](https://github.com/Talented-Q/POSTER_V2). Verifique especificamente as anotações do **AffectNet+**: uma distribuição com outro esquema não é intercambiável sem adaptação.

Registre a versão do projeto antes de começar:

```bash
git rev-parse HEAD
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Inicialize o POSTER++:

```bash
git submodule update --init --recursive
git submodule status
python -m pip check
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

### 2. Estrutura usada pelos scripts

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

Use `requirements.txt` para o fluxo completo. `requirements_interpretability.txt` é o arquivo original usado pelo fluxo de interpretabilidade.

### 3. Gerar os metadados e o `Baseline`

> **Antes de extrair:** guarde uma cópia dos CSVs auditados de `data_meta/` e trabalhe em uma cópia limpa do projeto. A extração pode substituir as correções manuais. Para repetir a geometria do artigo, gere o Baseline e recoloque os CSVs auditados compatíveis com os mesmos IDs antes da renderização. Para reconstruir a geometria do zero, faça a auditoria da etapa 4; os cliques podem mudar os resultados.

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

Na versão documentada, os CSVs de referência têm 3.068 registros do RAF-DB e 3.500 do AffectNet+. O RAF-DB tem 2.965 linhas `AUDITED` e 103 `MANUAL_SUCCESS`; o AffectNet+ tem 3.500 linhas `AUDITED`.

### 4. Auditar as imagens com falha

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

### 5. Renderizar HMD, olhos reais e texturas

Ainda em `scripts/generation/`, confira os 14 PNGs (dois lados para cada expressão). Se faltar um arquivo, corrija antes de renderizar: o uso silencioso de olhos reais altera a condição sintética.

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

### 6. Validar IDs, classes e condições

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

**Critério para prosseguir:** em `pairing.json`, confira `eligible_ids` de 3.068 e 3.500, listas vazias em `class_conflict_ids` e `shared_but_ineligible`, e nenhuma diferença em `missing_vs_baseline` ou `extra_vs_baseline` nas dez condições. Contagens iguais não garantem IDs iguais.

### 7. Avaliar classificação com POSTER++

Este caminho gera relatórios separados por condição. Se o objetivo for a execução conjunta com Grad-CAM, a etapa 9 também calcula as métricas de classificação.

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

### 8. Rodar Grad-CAM e perturbações

#### Testes

```bash
python -B -m unittest scripts.analysis.test_poster_interpretability
```

#### Teste rápido: os dois exemplos do artigo

Use nomes novos para cada execução. A seleção abaixo restringe a inferência, mas ainda precisa das pastas e dos metadados para indexar as condições.

```bash
python -B -m scripts.evaluation.eval_poster_interpretability \
  --out exemplos_poster --selection paper --conditions all \
  --predicted-cam --device cpu --threads 4 --batch-size 8
python -B -m scripts.analysis.verify_poster_interpretability exemplos_poster
```

Procure `verification.json` com `"verified": true` em `results/POSTER_V2/interpretability/runs/exemplos_poster/`. Compare os PNGs em `figures/` com os alvos e as predições da [seção Grad-CAM](../../README.md#grad-cam). A verificação avalia a integridade dos artefatos, não a correção da predição.

#### Amostra estratificada e figuras de análise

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

### 9. Execução completa

A execução de referência utilizou uma RTX 5070 com PyTorch 2.7.1+cu128 e torchvision 0.22.1. Os comandos abaixo usam CPU para portabilidade. Em ambiente CUDA compatível, troque `--device cpu` por `--device cuda` tanto na execução quanto na retomada. Confira antes:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Reserve espaço para as cópias de entrada, grades, máscaras e tabelas. O processamento por blocos permite retomar sem refazer blocos já verificados.

```bash
python -B -u -m scripts.evaluation.eval_poster_full \
  --out full \
  --device cpu \
  --threads 4 \
  --batch-size 24 \
  --shard-size 32

python -B -m scripts.analysis.summarize_poster_full --run full
```

Se houver interrupção, mantenha os mesmos parâmetros, acrescente `--resume` e consolide novamente após a conclusão:

```bash
python -B -u -m scripts.evaluation.eval_poster_full \
  --out full \
  --device cpu \
  --threads 4 \
  --batch-size 24 \
  --shard-size 32 \
  --resume
python -B -m scripts.analysis.summarize_poster_full --run full
```

O fluxo completo exige os 3.068 IDs do RAF-DB e os 3.500 do AffectNet+ em todas as dez condições. O consolidador produz `summary.json`, `report.md` e tabelas em `results/POSTER_V2/interpretability/runs/full/complete/`.

### 10. Comparar sua execução com o artigo

```bash
RUN=results/POSTER_V2/interpretability/runs/full/complete
python docs/poster/conferir.py "$RUN"
```

Além de conferir as matrizes, o script mostra as diferenças em relação aos valores de referência e conta correções e novos erros por ID a partir de `tables/predictions.csv`. Para investigar desvios, compare [o resumo da execução](./dados/summary.json) com o seu `summary.json`:

| Campo | Referência | Significado |
|---|---:|---|
| `inputs` / `paired_inputs` | 65.680 / 65.680 | Entradas avaliadas e pareadas |
| `valid_true_cams` | 65.680 | Um mapa da classe verdadeira por entrada |
| `valid_maps` | 97.522 | Inclui 31.842 mapas adicionais da classe predita em erros |
| `valid_perturbations` | 768.124 | Intervenções que modificaram pixels |
| `max_logit_diff` | 0 | Maior diferença absoluta registrada ao instrumentar o modelo |

As contagens de erros e mapas adicionais podem mudar com a execução. Na [comparação histórica](./dados/historical_comparison.csv), a acurácia coincidiu em 19 de 20 condições. Para `VR_Eyes_Surprise` no RAF-DB, o resultado passou de 32,01% para 32,04%, diferença líquida de um acerto. Os gráficos do README usam a execução completa mais recente do estudo.

Para investigar uma imagem, filtre os CSVs pelo mesmo trio `base`, `id`, `condition`:

- `tables/predictions.csv`: classe predita, acerto e escores. Compare a classe verdadeira com a maior concorrente.
- `tables/gradcam.csv`: confira o alvo antes de comparar mapas. Os caminhos de artefatos partem de `runs/full/`, não de `complete/tables/`.
- `tables/perturbations.csv`: compare apenas intervenções válidas, alinhando também o método. Para reproduzir a diferença pareada, subtraia o controle da face inferior **antes** de calcular a mediana. [Resumo por região](./dados/perturbation_summary.csv).

## Diagnóstico

| Sintoma | O que conferir |
|---|---|
| Pasta não encontrada na geração | Execute os scripts 01 a 03 dentro de `scripts/generation/`. A entrada é `AffectNet+`, mas a pasta processada é `AffectNet`. |
| Menos IDs do que o esperado | Revise falhas, ignorados, rótulos oficiais e as listas de diferenças em `pairing.json`. Não duplique imagens para completar a contagem. |
| Métricas por classe incoerentes | Respeite a ordem de saída de cada checkpoint; não presuma ordem alfabética. |
| Execução já existe | Escolha outro nome para o piloto. Para retomar a execução completa, mantenha os parâmetros e use `--resume`. |
| CUDA indisponível | Confira a instalação de PyTorch e torchvision ou execute em CPU. |
| Acurácia próxima, mas não idêntica | Compare versões, pesos, partições, geometria auditada, arquivos de textura e configurações antes de interpretar a diferença. |


[Voltar ao README](../../README.md)

## Figuras do README

Na raiz, execute `python -m pip install matplotlib numpy` e `python docs/poster/figuras.py`. O script recria os dois gráficos e o painel Grad-CAM com as tabelas e grades incluídas. A fonte Poppins acompanha sua [licença](fontes/OFL.txt).

Os arquivos de referência não incluem as predições individuais completas. As contagens de transições e os escores dos exemplos vêm da análise do artigo. Apenas uma execução completa permite reconferir as transições por ID. Consulte [POSTER++](https://doi.org/10.1016/j.patcog.2024.110951) e [Grad-CAM](https://doi.org/10.1109/ICCV.2017.74) para os métodos originais.
