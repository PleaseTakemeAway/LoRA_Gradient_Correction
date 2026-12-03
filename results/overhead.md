Task mrpc, RoBERTa-base, r=8, batch 32, 300 steps, bf16, run one at a time.

| method | ms/step | vs vanilla | peak GPU MB |
|---|---|---|---|
| vanilla | 26.6 | 1.00x | 1665 |
| lora_plus | 37.6 | 1.41x | 1665 |
| scaled_gd | 108.5 | 4.08x | 1665 |
| lora_pro | 105.9 | 3.98x | 1665 |
| lora_pro_x | 241.4 | 9.08x | 1665 |
| lora_pro_eqadam | 417.9 | 15.71x | 1776 |
