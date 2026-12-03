# lora-gradcorr

LoRA gradient 보정 방법(vanilla / LoRA+ / scaled GD / LoRA-Pro) 비교. 방법 간 차이는 `src/correct.py`의
gradient 변환 함수 하나에만 있고, 모델·데이터·optimizer·scheduler 코드는 모두 공유한다.

상태 (2026-12-03): M0–M5 완료. GLUE sweep 320 run(r=8 160, rank 축 160) 누락 0. M3(vanilla 재현)은 RTE·CoLA에서 부분 미달.

## 설치

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python transformers==4.46.2 datasets==2.19.1 pyyaml matplotlib pytest scipy scikit-learn numpy
```

## 재현 명령어

```bash
.venv/bin/python -m pytest tests -q                                   # 수식 검증 (16개)
.venv/bin/python scripts/sweep.py configs/toy/base.yaml --stage all --workers 48   # toy sweep (CPU, 수 분)
.venv/bin/python scripts/aggregate.py results/toy_base                # -> results/toy_base/summary.md, figs/
.venv/bin/python scripts/sweep.py configs/glue/main.yaml --stage all --workers 8 --gpus 6,7
.venv/bin/python scripts/aggregate.py results/glue_main
CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/bench_overhead.py     # 방법별 step 비용 (직렬 측정)
```

`sweep.py`는 2단계다. Stage 1은 seed 1개로 방법마다 LR 5점, stage 2는 validation 기준 최적 LR에서 seed 3개.
방법마다 LR 후보 수가 같지 않으면 assert로 실패한다. 완료된 run(JSONL 마지막 줄이 `final`)은 건너뛴다.
run 하나는 `results/<sweep>/runs/<run_id>.jsonl`이고 첫 줄에 config, git commit, seed가 들어 있다.

## 방법과 수식

$W = W_0 + sBA$, $g = \partial L/\partial W$, $g^A = sB^\top g$, $g^B = s\,gA^\top$, equivalent gradient $\tilde g = s(Bg^A + g^BA)$.

| method | 변환 | $\tilde g$ |
|---|---|---|
| `vanilla` | 없음 | $s^2(BB^\top g + gA^\top A)$ |
| `lora_plus` | 없음, $B$의 LR만 `lr_ratio`배 | |
| `scaled_gd` | $g^A \leftarrow \tfrac{1}{s^2}(B^\top B+\delta I)^{-1}g^A$, $g^B \leftarrow \tfrac{1}{s^2}g^B(AA^\top+\delta I)^{-1}$ | $P_Bg + gP_A$ |
| `lora_pro` | 위에 더해 $g^B \leftarrow (I-P_B)g^B$ | $P_Bg + gP_A - P_BgP_A$ |
| `lora_pro_x` | `lora_pro`에 $+XA$, $-BX$ ($X$는 Sylvester 방정식의 해) | `lora_pro`와 같음 |
| `lora_pro_eqadam` | 논문 Algorithm 2: Adam moment를 $m\times n$ 크기의 $\tilde g$에 유지 | |

논문(LoRA-Pro, arXiv 2407.18242v3) 본문과 대조한 결과:

- Thm 2.1의 닫힌 형태는 위 `lora_pro` 행과 같고, $X$는 임의다.
- Thm 2.3: $X$는 $B^\top BX + XAA^\top = -\tfrac{1}{s^2}(B^\top B)^{-1}g^A A^\top$의 해. `tests/test_correct.py::test_3b`가 이 식과 최소성을 수치로 확인한다.
- Algorithm 2(AdamW)는 $\tilde g$에 대해 moment와 bias correction을 적용한 뒤 다시 닫힌 형태에 넣는다. `lora_pro_eqadam`이 이것이다.
- 논문은 $B=0$ 초기화에서 $B^\top B$가 특이행렬이 되는 문제의 처리(damping 등)를 적지 않았다. 공식 코드의 해당 부분은 확인하지 못했다. 여기서는 $\delta I$를 더하고 $\delta$를 hyperparameter로 보고한다.
- 논문의 GLUE 실험은 T5-base, 모든 linear에 LoRA, $r=8$, $\alpha=16$이다. 이 repo의 GLUE 설정(RoBERTa-base, query/value)과 다르므로 논문 수치와 직접 비교할 수 없다.

고정한 것: backward → 보정 → clipping(기본 꺼짐) → step 순서, $A$·$B$의 weight decay 0, LoRA dropout 0.
$r\times r$ 연산은 float64로 하고, 같은 shape의 layer를 쌓아 한 번에 처리한다.

## 테스트 (M1)

`tests/test_correct.py`, float64, 16개 통과. 계획서의 6개(chain rule, scaled GD, LoRA-Pro, 최적성, rescaling 불변성, 재현성)에
더해 Sylvester $X$, $B=0$에서의 damping, Algorithm 2의 첫 step, batched 보정과 layer별 보정의 일치를 검사한다.

## Toy 결과 (M2)

$y = W^\ast x + \varepsilon$, $W^\ast = W_0 + \Delta$, $\mathrm{rank}(\Delta)=4$, $d=64$, 300 step. 6개 sweep, 1,341 run, 누락 0.
LR 선택 기준은 전체 구간의 평균 $\log_{10}$ validation loss(`val_logauc`)다. 최종 validation loss만 쓰면 noise floor에
도달한 LR들이 동률이 되어 선택이 무의미해졌기 때문에 바꿨다.

SGD, full batch, `toy_base`에서 $\|sBA-\Delta\|_F/\|\Delta\|_F \le 0.01$까지 걸린 step (seed 3개 평균, eval 간격 5):

| $\kappa(\Delta)$ | rank | vanilla | lora_plus | scaled_gd | lora_pro |
|---|---|---|---|---|---|
| 1 | 4 | 20 | 33 | 15 | 5 |
| 1 | 16 | 15 | 15 | 15 | 5 |
| 10 | 4 | 도달 못함 | 도달 못함 | 15 | 5 |
| 10 | 8 | 290 (seed 2개는 도달 못함) | 도달 못함 | 15 | 5 |
| 100 | 4 | 도달 못함 | 도달 못함 | 13 | 5 |
| 100 | 16 | 도달 못함 | 도달 못함 | 13 | 5 |

- vanilla는 $\Delta$가 잘 조건화된 경우($\kappa=1$) 수렴한다. $\kappa$가 커지면 300 step 안에 수렴하지 못한다.
- scaled GD와 LoRA-Pro의 수렴 step 수는 $\kappa(\Delta)$와 rank에 거의 무관하다.
- `lora_pro_x`는 `lora_pro`와 사실상 같은 곡선이다 (SGD에서 $X$는 $\tilde g$를 바꾸지 않는다).
- `lora_plus`(ratio 16)는 rank 16에서 최적 LR이 grid 상단 경계였다. 이 조건의 LoRA+ 수치는 과소평가일 수 있다.
- 입력 공분산이 나쁘면($\kappa(\Sigma)=100$) 보정 방법도 느려진다: scaled GD는 seed 3개 중 1개만 260 step에 도달 (`toy_xcond`).
- mini-batch와 noise가 커지면 방법 간 차이가 줄어든다 (`toy_noise_batch`).
- $d=256$에서도 같은 양상이다 (`toy_d256`).

AdamW (`toy_adamw`): 보정한 gradient를 AdamW에 넣으면 이점이 줄고 일정하지 않다. `lora_pro`는 rank 8에서 vanilla보다
느린 경우가 있었다. 논문의 Algorithm 2(`lora_pro_eqadam`)는 네 조건 모두에서 73–92 step으로 가장 빨랐다.
같은 조건에서 optimizer step 이후 실제 $\Delta W$와 $-g$의 cosine은 모든 방법이 0.33–0.42로 비슷했다
(raw 방향의 cosine은 vanilla 0.71, LoRA-Pro 1.00). 즉 AdamW 아래에서는 raw gradient의 정렬도가 실제 update의 정렬도를 말해주지 않는다.

$\delta$ (`toy_delta`): $10^{-12}$–$10^{-6}$에서는 결과가 같다. $r > r^\ast$(rank 16)에서는 $\delta=10^{-3}$ 이상이
최종 오차를 약 30% 낮췄다 (0.00070 → 0.00049). $\delta=1$은 수렴을 늦춘다 (5 → 37 step).

진단량과 테스트의 일관성: 진단 기록 33,817건에서 chain rule 오차 최대 $6\times10^{-16}$.
$\delta \le 10^{-6}$인 29,145건 중 LoRA-Pro의 cosine이 다른 방법보다 낮은 경우는 7건이며 원인은 확인하지 않았다.

toy의 ms/step은 48개 프로세스를 동시에 돌린 값이라 비용 비교에 쓰지 않는다.

전체 표와 그림: `results/toy_*/summary.md`, `results/toy_*/figs/`.

## 비용

`scripts/bench_overhead.py`, MRPC, RoBERTa-base, $r=8$, batch 32, bf16, 한 번에 하나씩 300 step:

| method | ms/step | vanilla 대비 | peak GPU MB |
|---|---|---|---|
| vanilla | 21.6 | 1.00x | 1665 |
| lora_plus | 20.3 | 0.94x | 1665 |
| scaled_gd | 20.1 | 0.93x | 1665 |
| lora_pro | 21.5 | 1.00x | 1665 |
| lora_pro_x | 24.0 | 1.11x | 1665 |
| lora_pro_eqadam | 27.3 | 1.26x | 1770 |

한 번만 측정했고 ±1 ms 정도의 차이는 잡음이다 (0.93x는 실제로 빠르다는 뜻이 아니다).

## GLUE (M3–M4)

설정: RoBERTa-base, attention query/value에 LoRA, $r=8$, $\alpha=8$, AdamW, batch 32, max length 256,
warmup 6% 후 linear decay, classifier head는 AdamW LR $5\times10^{-4}$ 고정(보정 없음).
공식 train에서 1,000개(또는 10%)를 떼어 validation으로 쓰고 LR은 여기서 고른다.
공식 validation set을 test로 쓰며 run의 마지막에 한 번만 읽는다.

vanilla 재현 pilot (LR $5\times10^{-4}$, seed 0, test = 공식 dev):

| task | step | 이 repo | LoRA 논문 (RoBERTa-base, 기억에 의한 수치) |
|---|---|---|---|
| MRPC (acc) | 3000 | 89.0 | 89.7 |
| STS-B (Pearson) | 4000 | 90.3 | 91.5 |
| CoLA (MCC) | 5000 | 57.8 | 63.4 |
| RTE (acc) | 3000 | 75.5 | 86.6 |

MRPC, STS-B는 1점 안팎이고 CoLA는 5.6점, RTE는 11점 낮다. 논문 수치는 원문과 대조하지 않았다.
이 repo는 train의 10%를 validation으로 떼고, 학습 step이 논문보다 짧고(CoLA 약 21 epoch), LR 하나만 돌렸다.
RTE의 차이가 어디서 오는지는 확인하지 않았다. 따라서 M3의 통과 기준은 MRPC·STS-B에서만 충족했다.

본 sweep 결과 (stage 2: 선택된 LR × seed 3개, test는 종료 시 1회만 읽음, 평균 ± 표준편차 ×100). 전체 표와 진단은 `results/slides/slides.md`, `results/glue_main/summary.md`, `results/glue_rank/summary.md`.

| task | rank | vanilla | lora_plus | scaled_gd | lora_pro | lora_pro_eqadam |
|---|---|---|---|---|---|---|
| cola | 8 | 59.5 ± 0.6 | 60.2 ± 1.4 | 59.2 ± 0.8 | 59.0 ± 0.5 | 59.8 ± 0.7 |
| rte | 8 | 76.3 ± 2.6 | 74.8 ± 0.8 | 76.5 ± 0.4 | 76.5 ± 1.6 | 76.2 ± 1.7 |
| mrpc | 2 | 87.9 ± 1.2 | 87.8 ± 1.5 | 87.8 ± 0.7 | 88.0 ± 1.3 | 87.7 ± 1.2 |
| mrpc | 8 | 88.6 ± 0.9 | 88.1 ± 0.8 | 87.4 ± 0.3 | 87.4 ± 0.7 | 88.3 ± 0.5 |
| mrpc | 32 | 88.3 ± 0.5 | 88.0 ± 1.3 | 87.9 ± 0.7 | 88.2 ± 0.7 | 88.3 ± 0.7 |
| stsb | 2 | 90.2 ± 0.3 | 90.0 ± 0.2 | 90.4 ± 0.2 | 90.5 ± 0.3 | 90.5 ± 0.0 |
| stsb | 8 | 90.1 ± 0.2 | 90.5 ± 0.0 | 90.4 ± 0.6 | 90.6 ± 0.1 | 90.2 ± 0.3 |
| stsb | 32 | 90.6 ± 0.2 | 90.7 ± 0.1 | 90.8 ± 0.2 | 90.3 ± 0.1 | 90.9 ± 0.2 |

요약:

- 최종 성능: 어떤 보정 방법도 vanilla 대비 seed 편차를 넘는 일관된 이득이 없다. STS-B에서 +0.2~0.5점 경향, MRPC r=8에서는 scaled_gd·lora_pro가 −1.1점.
- 같은 iterate에서의 정렬: cos(G, G~)가 vanilla 0.17–0.27 → scaled_gd·lora_pro 0.23–0.52로 오르고 rank가 클수록 차이가 커진다(MRPC r=2 +0.03, r=32 +0.25). lora_pro의 오차는 rank-r 한계(irreducible)와 일치한다. LoRA+는 vanilla보다 낮다(0.09–0.14).
- AdamW step 이후 실제 ΔW: 모든 방법에서 cos 0.02–0.12. 순서는 유지되나(eqadam > lora_pro ≈ scaled_gd > vanilla) 절대값이 작다.
- ΔP–ΔE 상관(96점): Spearman −0.06 ~ +0.01. 정렬 개선이 성능 개선을 설명하지 못한다.
- LR grid 가장자리 선택 9건(STS-B 위주, `selection.json`의 `at_grid_edge`): 해당 셀은 grid를 넓히면 값이 바뀔 수 있다.

재생성: `python scripts/analyze_slides.py results/glue_main results/glue_rank`

## 한계

- 기본 `lora_pro`는 보정한 gradient를 AdamW에 넣는 방식이고 논문의 AdamW 변형과 다르다. 논문 방식은 `lora_pro_eqadam`이다.
- `lora_pro_eqadam`은 $m\times n$ moment를 layer마다 유지한다. RoBERTa-base의 24개 layer에서는 약 100 MB였다.
- GLUE는 작은 task 4개와 RoBERTa-base만 다룬다.
