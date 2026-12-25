| Modelo | Valor exacto para `MODEL_NAME` | Pesos BF16 | KV 20k | VRAM eficiente | VRAM 4-bit | RAM recomendada |
|---|---|---:|---:|---:|---:|---:|
| Qwen2 0.5B | `Qwen/Qwen2-0.5B-Instruct` | 0,92 GB | 0,23 GB | ~2,2 GB | ~1,7 GB | 4 GB |
| Qwen2 1.5B | `Qwen/Qwen2-1.5B-Instruct` | 2,88 GB | 0,53 GB | ~4,5 GB | ~2,7 GB | 6 GB |
| Qwen2.5 0.5B | `Qwen/Qwen2.5-0.5B-Instruct` | 0,92 GB | 0,23 GB | ~2,2 GB | ~1,7 GB | 4 GB |
| Qwen2.5 1.5B | `Qwen/Qwen2.5-1.5B-Instruct` | 2,88 GB | 0,53 GB | ~4,5 GB | ~2,7 GB | 6 GB |
| Qwen2.5 3B | `Qwen/Qwen2.5-3B-Instruct` | 5,75 GB | 0,69 GB | ~7,5 GB | ~3,7 GB | 10 GB |
| Qwen3 0.6B | `Qwen/Qwen3-0.6B` | 1,11 GB | 2,14 GB | ~4,3 GB | ~3,7 GB | 6 GB |
| Qwen3 1.7B | `Qwen/Qwen3-1.7B` | 3,20 GB | 2,14 GB | ~6,4 GB | ~4,5 GB | 8 GB |
| Qwen3 4B | `Qwen/Qwen3-4B` | 7,49 GB | 2,75 GB | ~11,3 GB | ~6,4 GB | 16 GB |


Consideraciones
Las cifras “atención eficiente” asumen SDPA/Flash Attention funcionando correctamente.
La atención estándar puede elevar temporalmente Qwen3-0.6B a más de 20–25 GB durante el prefill.
4-bit reduce pesos, pero reduce relativamente poco la caché KV.
Entrenar LoRA necesita bastante más memoria que inferir.
Cifras en GB decimales; conviene reservar 1–2 GB adicionales.



