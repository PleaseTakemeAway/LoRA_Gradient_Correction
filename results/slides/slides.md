# Slide numbers (stage-2 runs: selected LR, test read once)

runs used: 120, missing: 0 

## Performance (test, mean ± std over seeds, x100)

| task | rank | vanilla | lora_plus | scaled_gd | lora_pro | lora_pro_eqadam |
|---|---|---|---|---|---|---|
| cola | 8 | 59.5 ± 0.6 (lr 0.001) | 60.2 ± 1.4 (lr 0.0002) | 59.2 ± 0.8 (lr 0.001) | 59.0 ± 0.5 (lr 0.002) | 59.8 ± 0.7 (lr 0.0001) |
| mrpc | 2 | 87.9 ± 1.2 (lr 0.001) | 87.8 ± 1.5 (lr 5e-05) | 87.8 ± 0.7 (lr 0.001) | 88.0 ± 1.3 (lr 0.002) | 87.7 ± 1.2 (lr 5e-05) |
| mrpc | 8 | 88.6 ± 0.9 (lr 0.001) | 88.1 ± 0.8 (lr 0.0001) | 87.4 ± 0.3 (lr 0.0005) | 87.4 ± 0.7 (lr 0.0005) | 88.3 ± 0.5 (lr 5e-05) |
| mrpc | 32 | 88.3 ± 0.5 (lr 0.0005) | 88.0 ± 1.3 (lr 2e-05) | 87.9 ± 0.7 (lr 0.0002) | 88.2 ± 0.7 (lr 0.001) | 88.3 ± 0.7 (lr 5e-05) |
| rte | 8 | 76.3 ± 2.6 (lr 0.001) | 74.8 ± 0.8 (lr 0.0002) | 76.5 ± 0.4 (lr 0.002) | 76.5 ± 1.6 (lr 0.002) | 76.2 ± 1.7 (lr 5e-05) |
| stsb | 2 | 90.2 ± 0.3 (lr 0.002) | 90.0 ± 0.2 (lr 0.0005) | 90.4 ± 0.2 (lr 0.005) | 90.5 ± 0.3 (lr 0.005) | 90.5 ± 0.0 (lr 0.0002) |
| stsb | 8 | 90.1 ± 0.2 (lr 0.002) | 90.5 ± 0.0 (lr 0.0002) | 90.4 ± 0.6 (lr 0.005) | 90.6 ± 0.1 (lr 0.002) | 90.2 ± 0.3 (lr 0.0005) |
| stsb | 32 | 90.6 ± 0.2 (lr 0.0005) | 90.7 ± 0.1 (lr 5e-05) | 90.8 ± 0.2 (lr 0.001) | 90.3 ± 0.1 (lr 0.001) | 90.9 ± 0.2 (lr 0.0002) |

## RQ1: gain over vanilla (paired by seed, points) vs rank

| task | method | r=2 | r=8 | r=32 |
|---|---|---|---|---|
| cola | lora_plus | - | +0.66 ± 1.68 | - |
| cola | lora_pro | - | -0.51 ± 1.07 | - |
| cola | lora_pro_eqadam | - | +0.33 ± 1.13 | - |
| cola | scaled_gd | - | -0.25 ± 0.26 | - |
| mrpc | lora_plus | -0.08 ± 0.62 | -0.49 ± 0.25 | -0.33 ± 1.23 |
| mrpc | lora_pro | +0.08 ± 0.28 | -1.14 ± 0.14 | -0.16 ± 0.62 |
| mrpc | lora_pro_eqadam | -0.16 ± 0.86 | -0.25 ± 0.42 | +0.00 ± 0.25 |
| mrpc | scaled_gd | -0.08 ± 1.16 | -1.14 ± 0.62 | -0.41 ± 1.21 |
| rte | lora_plus | - | -1.44 ± 3.21 | - |
| rte | lora_pro | - | +0.24 ± 1.99 | - |
| rte | lora_pro_eqadam | - | -0.12 ± 2.92 | - |
| rte | scaled_gd | - | +0.24 ± 2.66 | - |
| stsb | lora_plus | -0.16 ± 0.17 | +0.45 ± 0.27 | +0.06 ± 0.23 |
| stsb | lora_pro | +0.33 ± 0.52 | +0.54 ± 0.23 | -0.34 ± 0.33 |
| stsb | lora_pro_eqadam | +0.37 ± 0.30 | +0.16 ± 0.55 | +0.27 ± 0.25 |
| stsb | scaled_gd | +0.22 ± 0.42 | +0.37 ± 0.72 | +0.15 ± 0.33 |

## Analysis 1a: same-iterate alignment with the full gradient
(measured on the iterates of vanilla runs, mean over diag steps > 1, seeds and 3 layers; E = ||G - G~||/||G||; raw E depends on the step scale, cos does not)

| task | rank | cos vanilla | cos lora_plus | cos scaled_gd | cos lora_pro | E vanilla | E lora_plus | E scaled_gd | E lora_pro | irreducible |
|---|---|---|---|---|---|---|---|---|---|---|
| cola | 8 | 0.247 | 0.143 | 0.356 | 0.357 | 1.444 | 6.668 | 0.907 | 0.906 | 0.906 |
| mrpc | 2 | 0.222 | 0.142 | 0.248 | 0.248 | 1.079 | 3.526 | 0.949 | 0.949 | 0.949 |
| mrpc | 8 | 0.232 | 0.124 | 0.361 | 0.362 | 1.159 | 6.142 | 0.901 | 0.900 | 0.900 |
| mrpc | 32 | 0.269 | 0.132 | 0.512 | 0.517 | 1.041 | 5.624 | 0.831 | 0.828 | 0.827 |
| rte | 8 | 0.247 | 0.138 | 0.341 | 0.342 | 1.307 | 5.789 | 0.912 | 0.911 | 0.911 |
| stsb | 2 | 0.166 | 0.091 | 0.230 | 0.231 | 1.130 | 7.349 | 0.957 | 0.956 | 0.956 |
| stsb | 8 | 0.170 | 0.090 | 0.324 | 0.326 | 1.243 | 9.202 | 0.927 | 0.925 | 0.925 |
| stsb | 32 | 0.243 | 0.143 | 0.510 | 0.518 | 1.006 | 5.670 | 0.833 | 0.826 | 0.826 |

## Analysis 1b: alignment of the actual update dW after the optimizer step (each method's own run)

| task | rank | cos vanilla | cos lora_plus | cos scaled_gd | cos lora_pro | cos lora_pro_eqadam | E vanilla | E lora_plus | E scaled_gd | E lora_pro | E lora_pro_eqadam |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cola | 8 | 0.042 | 0.041 | 0.062 | 0.061 | 0.081 | 0.998 | 0.999 | 0.997 | 0.997 | 0.994 |
| mrpc | 2 | 0.040 | 0.022 | 0.042 | 0.044 | 0.078 | 0.998 | 0.999 | 0.998 | 0.998 | 0.995 |
| mrpc | 8 | 0.031 | 0.042 | 0.056 | 0.053 | 0.095 | 0.999 | 0.998 | 0.997 | 0.997 | 0.992 |
| mrpc | 32 | 0.042 | 0.072 | 0.075 | 0.079 | 0.110 | 0.998 | 0.997 | 0.995 | 0.995 | 0.989 |
| rte | 8 | 0.040 | 0.030 | 0.041 | 0.047 | 0.074 | 0.998 | 0.999 | 0.998 | 0.997 | 0.994 |
| stsb | 2 | 0.038 | 0.032 | 0.038 | 0.041 | 0.066 | 0.999 | 0.999 | 0.999 | 0.999 | 0.995 |
| stsb | 8 | 0.038 | 0.048 | 0.060 | 0.062 | 0.082 | 0.999 | 0.998 | 0.997 | 0.997 | 0.994 |
| stsb | 32 | 0.060 | 0.070 | 0.086 | 0.075 | 0.116 | 0.997 | 0.996 | 0.995 | 0.996 | 0.988 |

## Analysis 2: spectrum of the full gradient (vanilla runs)

| task | rank | layer | rho_r | rho_2r | erank | irreducible resid |
|---|---|---|---|---|---|---|
| cola | 8 | L0.query | 0.843 | 0.935 | 47.1 | 0.956 |
| cola | 8 | L5.value | 0.996 | 0.998 | 12.6 | 0.987 |
| cola | 8 | L11.value | 0.986 | 0.996 | 15.7 | 0.775 |
| mrpc | 2 | L0.query | 0.399 | 0.537 | 115.5 | 0.989 |
| mrpc | 2 | L5.value | 0.976 | 0.988 | 20.3 | 0.992 |
| mrpc | 2 | L11.value | 0.922 | 0.964 | 15.8 | 0.867 |
| mrpc | 8 | L0.query | 0.708 | 0.836 | 101.1 | 0.964 |
| mrpc | 8 | L5.value | 0.993 | 0.997 | 20.9 | 0.983 |
| mrpc | 8 | L11.value | 0.991 | 0.998 | 13.0 | 0.753 |
| mrpc | 32 | L0.query | 0.934 | 0.979 | 99.2 | 0.908 |
| mrpc | 32 | L5.value | 0.999 | 1.000 | 19.9 | 0.922 |
| mrpc | 32 | L11.value | 1.000 | 1.000 | 12.0 | 0.652 |
| rte | 8 | L0.query | 0.698 | 0.830 | 111.0 | 0.969 |
| rte | 8 | L5.value | 0.994 | 0.997 | 21.8 | 0.985 |
| rte | 8 | L11.value | 0.987 | 0.997 | 15.6 | 0.779 |
| stsb | 2 | L0.query | 0.386 | 0.509 | 157.9 | 0.986 |
| stsb | 2 | L5.value | 0.973 | 0.986 | 34.9 | 0.996 |
| stsb | 2 | L11.value | 0.933 | 0.966 | 28.7 | 0.887 |
| stsb | 8 | L0.query | 0.638 | 0.766 | 162.6 | 0.966 |
| stsb | 8 | L5.value | 0.991 | 0.995 | 35.5 | 0.983 |
| stsb | 8 | L11.value | 0.981 | 0.991 | 29.4 | 0.826 |
| stsb | 32 | L0.query | 0.867 | 0.948 | 165.7 | 0.908 |
| stsb | 32 | L5.value | 0.997 | 0.999 | 38.7 | 0.921 |
| stsb | 32 | L11.value | 0.998 | 1.000 | 25.9 | 0.649 |

## Analysis 3: dP vs dE over (task, rank, seed)
dP = test(method) - test(vanilla), same seed, points. dE_same / dcos_same: same-iterate alignment gain on the vanilla run (eqadam uses the lora_pro direction). dE_step / dcos_step: post-step alignment, method run minus vanilla run.

| subset | n | Spearman dE_same | dcos_same | dE_step | dcos_step |
|---|---|---|---|---|---|
| all | 96 | -0.01 | -0.01 | +0.01 | -0.06 |
| lora_plus | 24 | -0.13 | +0.10 | +0.05 | +0.03 |
| scaled_gd | 24 | -0.07 | +0.02 | +0.02 | -0.22 |
| lora_pro | 24 | -0.03 | -0.16 | -0.30 | -0.27 |
| lora_pro_eqadam | 24 | +0.07 | -0.02 | -0.31 | -0.38 |
| task=cola | 12 | -0.30 | -0.31 | -0.23 | -0.28 |
| task=mrpc | 36 | -0.18 | -0.01 | -0.04 | -0.16 |
| task=rte | 12 | -0.03 | +0.26 | +0.16 | +0.26 |
| task=stsb | 36 | +0.20 | -0.04 | +0.13 | +0.11 |

## Cost in the sweep (sec/step under shared GPUs, mean over runs)

| method | sec/step | ratio to vanilla |
|---|---|---|
| vanilla | 0.0658 | 1.00 |
| lora_plus | 0.0673 | 1.02 |
| scaled_gd | 0.0720 | 1.09 |
| lora_pro | 0.0698 | 1.06 |
| lora_pro_eqadam | 0.0857 | 1.30 |
