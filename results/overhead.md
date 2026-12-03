Task mrpc, RoBERTa-base, r=8, batch 32, 300 steps, bf16, run one at a time.

| method | ms/step | vs vanilla | peak GPU MB |
|---|---|---|---|
| vanilla | 21.6 | 1.00x | 1665 |
| lora_plus | 20.3 | 0.94x | 1665 |
| scaled_gd | 20.1 | 0.93x | 1665 |
| lora_pro | 21.5 | 1.00x | 1665 |
| lora_pro_x | 24.0 | 1.11x | 1665 |
| lora_pro_eqadam | 27.3 | 1.26x | 1770 |
