# Reconhecimento de expressões faciais sob oclusão por HMD

![POSTER++: mapas reais de raiva para a mesma imagem. O modelo previu raiva na foto original, tristeza com o visor simulado e raiva após a reinserção dos olhos originais.](docs/poster/img/capa.png)

**O que se ganha ao devolver os olhos a uma face parcialmente encoberta?** Para o POSTER++, os olhos da própria fotografia recuperaram cerca de um quinto da perda de acurácia. Mas, para cada 100 erros corrigidos, surgiram cerca de **48 novos erros**. Nenhuma das sete texturas sintéticas testadas superou a face ocluída sem reinserção.

[Resultados](#resultados) · [Grad-CAM](#grad-cam) · [Conferir os números](#conferir-os-números) · [Reproduzir o experimento](#reproduzir-o-experimento) · [Diagnóstico](#diagnóstico)

## Por que comparar com a face ocluída?

Uma câmera externa pode registrar o sorriso de quem usa um visor de realidade virtual (*head-mounted display*, HMD), mas não o movimento das sobrancelhas. Se a classificação alimentar um avatar, uma reconstrução que transforma um acerto em erro também tem um custo.

Comparar uma reconstrução **só com o rosto completo** mede quanto ainda falta recuperar. Compará-la **com a mesma imagem sob HMD** revela se inserir olhos é melhor do que usar apenas a parte visível. Mantivemos os pesos do [POSTER++](https://github.com/Talented-Q/POSTER_V2), o identificador e a expressão de referência fixos em cada comparação.

| Condição | O que o modelo recebe | Pergunta |
|---|---|---|
| `Baseline` | Fotografia sem intervenção | Quanto o modelo reconhece com a face completa? |
| `HMD` | Tarja preta alinhada à face | Quanto se perde com a oclusão? |
| `Real_Eyes` | Tarja com os dois olhos recortados da própria foto | Quanto se recupera com informação ocular original? |
| `VR_Eyes_*` | Uma das sete texturas sintéticas sobre a tarja | O padrão inserido ajuda ou induz confusões? |

Cada textura é aplicada a **todas** as expressões. Em `VR_Eyes_Surprise`, por exemplo, uma foto rotulada como raiva continua sendo avaliada como raiva. As dez versões não são dez observações independentes.

## Resultados

Foram avaliadas **6.568 imagens de referência**: 3.068 do teste do RAF-DB e 3.500 da validação do AffectNet+ (500 por classe). As dez condições geraram **65.680 entradas pareadas**. Não houve ajuste fino.

![Acurácia antes da oclusão, sob HMD e com olhos originais. Recuperação de 20,5% e 22,6% da perda.](docs/poster/img/recuperacao.png)

| Condição | RAF-DB · acurácia | F1 macro | AffectNet+ · acurácia | F1 macro |
|---|---:|---:|---:|---:|
| Original | 92,21% | 0,8739 | 67,43% | 0,6725 |
| HMD | 70,63% | 0,5831 | 45,43% | 0,4247 |
| Olhos originais | 75,07% | 0,6205 | 50,40% | 0,4826 |

A recuperação é o ganho sobre o HMD dividido pela perda inicial: `(Real_Eyes − HMD) / (Baseline − HMD)`. Usamos as acurácias antes do arredondamento. No RAF-DB, o ganho de **4,43 pontos percentuais** recuperou **20,5%** da perda de 21,58 pontos. O F1 macro, que dá o mesmo peso às sete classes, recuperou apenas **12,9%** da perda nessa base.

### Quais decisões mudaram?

| HMD → olhos originais | RAF-DB | AffectNet+ |
|---|---:|---:|
| Erros corrigidos / erros sob HMD | 261 / 765 (34,1%) | 338 / 1.910 (17,7%) |
| Acertos perdidos / acertos sob HMD | 125 / 2.167 (5,8%) | 164 / 1.590 (10,3%) |
| Saldo de acertos | **+136** | **+174** |

O AffectNet+ teve o maior ganho em pontos percentuais, mas a menor proporção de erros corrigidos. No RAF-DB, o *recall* de surpresa subiu de 50,15% para 81,46%, enquanto o de neutro caiu de 92,35% para 84,85%. **O saldo não mostra quais expressões foram prejudicadas.**

### Quando inserir olhos piora o reconhecimento

![Diferença de acurácia de cada textura em relação ao HMD. Surpresa e medo apresentam as maiores quedas nas duas bases.](docs/poster/img/texturas.png)

Com a textura de surpresa, entre 2.739 fotos do RAF-DB que **não** eram de surpresa, as predições incorretas dessa classe passaram de 54 para 1.978 (2,0% → 72,2%). No AffectNet+, a mesma textura levou a uma resposta diferente: **medo** concentrou 71,23% das 3.500 predições. O primeiro percentual mede falsos positivos entre outras classes; o segundo descreve todas as saídas.

[Resultados das 20 combinações](docs/poster/dados/classification_metrics.csv) · [Métricas por classe](docs/poster/dados/per_class_metrics.csv) · [Matrizes de confusão](docs/poster/dados/confusion_matrices.csv)

## Grad-CAM

O mapa responde a uma pergunta específica: **quais regiões da representação visual contribuíram positivamente para o escore da classe de referência?** Mantivemos o alvo fixo, inclusive quando o modelo errou. As imagens abaixo mostram as grades reais, sem fotografias nem mapas simulados. As cores são comparáveis dentro de cada linha, não entre rostos.

![No RAF-DB o alvo é raiva; no AffectNet+ é alegria. Os mapas são da classe de referência, e o texto inferior indica a classe predita.](docs/poster/img/gradcam.png)

- **RAF-DB, `test_0017`:** ao trocar os olhos originais pela textura de surpresa, o escore de raiva aumentou de 3,82 para 4,17. Mesmo assim, surpresa venceu com 6,38. Para entender a troca de classe, é preciso olhar também para a concorrente.
- **AffectNet+, `646`:** a predição já era neutro antes da oclusão. Sob HMD, a região da boca aparece destacada para alegria, mas as três intervenções na face inferior **aumentaram** o escore de alegria. Uma região destacada não garante que alterá-la reduza o escore.

### Do mapa ao teste de sensibilidade

O Grad-CAM usa o gradiente do logit final em relação a `ir_back.body3`, uma grade de 14 × 14 do IR50 antes da fusão. A fração de intensidade positiva dentro do mesmo polígono do visor diminuiu em **86,0%** das imagens do RAF-DB e **94,7%** do AffectNet+ ao passar da face completa para HMD. Isso não é uma porcentagem de confiança.

Para testar a resposta do modelo completo, alteramos áreas equivalentes nos olhos visíveis, na face inferior, na borda do visor e em um controle externo à face. Medimos `queda = logit original − logit após a intervenção` para o mesmo alvo. Sob HMD, calculamos **por imagem** a queda na face inferior menos a queda no controle e depois tomamos a mediana.

| Método | RAF-DB | AffectNet+ |
|---|---:|---:|
| Desfoque gaussiano | +0,070 | +0,241 |
| Mediana RGB local | +0,272 | +0,340 |
| Cinza fixo (127, 127, 127) | +0,707 | +0,478 |

A mediana foi positiva nos três métodos. Já a diferença foi positiva **nos três ao mesmo tempo** em 46,0% e 62,7% dos casos elegíveis, respectivamente. A tendência agregada não se aplica a todos os rostos.

> **Limites.** Avaliamos imagens estáticas, oclusão simulada e um checkpoint por base. Os olhos originais são um controle idealizado, não uma captura por HMD físico. Os testes não isolam textura, bordas e contraste nem a contribuição individual da atenção cruzada ou do Transformer. Não avaliamos animação de avatares ou desempenho em tempo real.

## Conferir os números

Na raiz do repositório, com Python 3.11, sem GPU, fotografias ou pesos:

```bash
python3.11 docs/poster/conferir.py
```

O script recalcula acurácia e F1 macro das 20 matrizes e compara com os CSVs. Para regenerar as quatro imagens deste README com os dados incluídos, use um ambiente com NumPy e Matplotlib:

```bash
python -m pip install numpy matplotlib
python docs/poster/figuras.py
```

Os [dados de referência](docs/poster/dados/) incluem tabelas agregadas e dez grades por exemplo. Os totais de transições, as medidas do polígono, os logits dos exemplos e as medianas pareadas vêm da análise do artigo. **Não é possível reconstruir todas essas medidas só com as tabelas agregadas.** A execução completa abaixo produz os registros individuais. A análise do polígono requer projetar sua geometria sobre a grade e ponderar cada célula pela fração de área coberta.

## Reproduzir o experimento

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

Procure `verification.json` com `"verified": true` em `results/POSTER_V2/interpretability/runs/exemplos_poster/`. Compare os PNGs em `figures/` com os alvos e as predições da seção Grad-CAM. A verificação avalia a integridade dos artefatos, não a correção da predição.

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

Além de conferir as matrizes, o script mostra as diferenças em relação aos valores de referência e conta correções e novos erros por ID a partir de `tables/predictions.csv`. Para investigar desvios, compare [o resumo da execução](docs/poster/dados/summary.json) com o seu `summary.json`:

| Campo | Referência | Significado |
|---|---:|---|
| `inputs` / `paired_inputs` | 65.680 / 65.680 | Entradas avaliadas e pareadas |
| `valid_true_cams` | 65.680 | Um mapa da classe verdadeira por entrada |
| `valid_maps` | 97.522 | Inclui 31.842 mapas adicionais da classe predita em erros |
| `valid_perturbations` | 768.124 | Intervenções que modificaram pixels |
| `max_logit_diff` | 0 | Maior diferença absoluta registrada ao instrumentar o modelo |

As contagens de erros e mapas adicionais podem mudar com a execução. Na [comparação histórica](docs/poster/dados/historical_comparison.csv), a acurácia coincidiu em 19 de 20 condições. Para `VR_Eyes_Surprise` no RAF-DB, o resultado passou de 32,01% para 32,04%, diferença líquida de um acerto. Os gráficos deste README usam a execução completa mais recente do estudo.

Para investigar uma imagem, filtre os CSVs pelo mesmo trio `base`, `id`, `condition`:

- `tables/predictions.csv`: classe predita, acerto e escores. Compare a classe verdadeira com a maior concorrente.
- `tables/gradcam.csv`: confira o alvo antes de comparar mapas. Os caminhos de artefatos partem de `runs/full/`, não de `complete/tables/`.
- `tables/perturbations.csv`: compare apenas intervenções válidas, alinhando também o método. Para reproduzir a diferença pareada, subtraia o controle da face inferior **antes** de calcular a mediana. [Resumo por região](docs/poster/dados/perturbation_summary.csv).

## Diagnóstico

| Sintoma | O que conferir |
|---|---|
| Pasta não encontrada na geração | Execute os scripts 01 a 03 dentro de `scripts/generation/`. A entrada é `AffectNet+`, mas a pasta processada é `AffectNet`. |
| Menos IDs do que o esperado | Revise falhas, ignorados, rótulos oficiais e as listas de diferenças em `pairing.json`. Não duplique imagens para completar a contagem. |
| Métricas por classe incoerentes | Respeite a ordem de saída de cada checkpoint; não presuma ordem alfabética. |
| Execução já existe | Escolha outro nome para o piloto. Para retomar a execução completa, mantenha os parâmetros e use `--resume`. |
| CUDA indisponível | Confira a instalação de PyTorch e torchvision ou execute em CPU. |
| Acurácia próxima, mas não idêntica | Compare versões, pesos, partições, geometria auditada, arquivos de textura e configurações antes de interpretar a diferença. |

## Artigo e autoria

**Reconhecimento de expressões faciais sob oclusão por HMD: o que a reinserção dos olhos recupera?**  
Camile Stefany Pereira da Silva e Gustavo Camargo Domingues · Voxar Labs, Centro de Informática, UFPE.

Este repositório avalia o [POSTER++ de Mao et al.](https://doi.org/10.1016/j.patcog.2024.110951) e emprega [Grad-CAM de Selvaraju et al.](https://doi.org/10.1109/ICCV.2017.74). A contribuição do estudo é o protocolo pareado de oclusão e reinserção ocular e a análise das mudanças de decisão. Não foi treinada uma nova arquitetura.

Antes de publicar artefatos de execução, revise as permissões de cada base. Evite versionar fotografias, cópias processadas, pesos ou diretórios de execução completos sem autorização.
