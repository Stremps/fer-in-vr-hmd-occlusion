![Reconhecimento de expressões faciais sob oclusão por HMD. POSTER++ no RAF-DB e AffectNet+.](docs/poster/img/capa.png)

Quando um visor de realidade virtual encobre parte do rosto, vale a pena reconstruir os olhos ou é melhor classificar apenas a parte visível?

Testamos o [POSTER++](https://github.com/Talented-Q/POSTER_V2) em **6.568 fotografias**, cada uma em dez condições: original, visor simulado (HMD), olhos da própria foto reinseridos e sete texturas oculares sintéticas. Mantivemos o rótulo de cada foto e os pesos do modelo fixos.

[Resultados](#resultados) · [Grad-CAM](#grad-cam) · [Reprodução](#reprodução) · [Guia completo](docs/poster/REPRODUCAO.md)

## Resultados

**Os olhos originais recuperaram cerca de um quinto da perda de acurácia.** Nenhuma das sete texturas sintéticas superou a condição com o visor e sem reinserção, nem em acurácia nem em F1 macro.

![Acurácia no RAF-DB: 92,21% na foto original, 70,63% com HMD e 75,07% com olhos reinseridos. No AffectNet+: 67,43%, 45,43% e 50,40%.](docs/poster/img/recuperacao.png)

Ao comparar as mesmas imagens antes e depois de reinserir os olhos originais, observamos **cerca de 48 novos erros para cada 100 corrigidos** nas duas bases.

| HMD → olhos originais | RAF-DB | AffectNet+ |
|---|---:|---:|
| Erros corrigidos | 261 | 338 |
| Acertos que passaram a erros | 125 | 164 |
| Saldo de acertos | +136 | +174 |

Para um avatar, importa também *qual* expressão mudou. No RAF-DB, a reinserção melhorou o reconhecimento de surpresa, mas reduziu o de expressões neutras.

<details>
<summary>Comparar as sete texturas sintéticas</summary>

![Variação da acurácia em pontos percentuais. As texturas de surpresa e medo causaram as maiores quedas nas duas bases.](docs/poster/img/texturas.png)

Aplicamos cada textura a todas as classes. Entre 2.739 imagens do RAF-DB que não eram de surpresa, o modelo previu surpresa em 54 com HMD e em 1.978 com a textura de surpresa.

</details>

[Métricas das 20 combinações](docs/poster/dados/classification_metrics.csv) · [Resultados por expressão](docs/poster/dados/per_class_metrics.csv) · [Matrizes de confusão](docs/poster/dados/confusion_matrices.csv)

## Grad-CAM

Cada linha acompanha uma fotografia. O mapa mostra a contribuição positiva para a **classe de referência** no ramo visual do POSTER++. O nome abaixo de cada mapa é a **predição**. Compare as cores apenas dentro da mesma linha.

![Mapas reais do IR50. Para raiva, o modelo previu raiva, tristeza, raiva e surpresa. Para alegria, previu neutro nas três primeiras condições e medo na última.](docs/poster/img/gradcam.png)

No primeiro exemplo, a textura de surpresa elevou o escore de raiva de 3,82 para 4,17 em relação aos olhos originais. Ainda assim, surpresa venceu com 6,38. O mapa de uma classe, sozinho, não explica a decisão entre as sete.

O estudo usa imagens estáticas e oclusão simulada. Os olhos originais servem como controle experimental; não foram capturados por um visor físico.

## Reprodução

Para recalcular a acurácia e o F1 macro das 20 matrizes incluídas, execute na raiz com Python 3.11. Não é necessário baixar pesos ou fotografias.

```bash
python docs/poster/conferir.py
```

Para gerar as dez condições, auditar os IDs, executar o POSTER++ e conferir os mapas e perturbações, siga o [guia de reprodução](docs/poster/REPRODUCAO.md). Essa etapa requer o repositório completo, os datasets e os checkpoints.

---

**Camile Stefany Pereira da Silva e Gustavo Camargo Domingues**  
