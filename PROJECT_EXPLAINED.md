# MTP Project — Explained Step by Step

شرح المشروع بالمصري، من البداية لحد نتائج Phase 1، بالأرقام والمعادلات وأماكن الكود.

## 1. إحنا بنعمل إيه أصلًا؟

```mermaid
flowchart TD
 A[Pretrained GPT-2 Small] --> B[Base NTP: 1 head]
 A --> C[Standard MTP: 2 heads]
 B --> D[Predict t+1]
 C --> E[Predict t+1]
 C --> F[Predict t+2]
 C -. Phase 2 .-> G[Improved MTP]
```

- **NTP:** يتوقع التوكن اللي جاي.
- **MTP:** يتوقع أكتر من توكن في المستقبل من نفس الـ context.
- **Improved MTP:** هنحسن طريقة عمل الـ MTP بناءً على الأبحاث.

إحنا نفذنا أول اتنين فقط.

## 2. اختيار الموديل — GPT-2 Small

استخدمنا pretrained model بدل التدريب من الصفر.

| الرقم | معناه |
|---|---|
| 124,439,808 | عدد الـ parameters القابلة للتعلم |
| 12 | عدد Transformer blocks |
| 768 | طول الـ vector اللي بيمثل كل token |
| 50,257 | حجم الـ vocabulary |
| 1,024 | أقصى context length أصلي |
| 128 | الـ context length اللي اخترناه |

**مكانه:** `scripts/download_model.py` لتحميل الموديل، `scripts/test_model.py` لاختباره، `pretrained/gpt2-small/` للأوزان والـ tokenizer.

## 3. الـ Dataset والـ Tokenization

استخدمنا WikiText-2، نصوص إنجليزية من Wikipedia.

| Split | Original rows | Tokens | Sequences |
|---|---:|---:|---:|
| Train | 36,718 | 2,403,644 | 18,778 |
| Validation | 3,760 | 248,461 | 1,941 |
| Test | 4,358 | 284,614 | 2,223 |

الـ rows مش بالضرورة جمل أو كلمات. الـ token ممكن يكون كلمة أو جزء منها أو علامة ترقيم. مثال توضيحي بأرقام افتراضية:

```text
I     love    artificial    intelligence
10    20      30            40
```

**مكانه:** `src/data/preprocessing.py`

```python
token_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
```

## 4. ليه بنخزن 130 token بدل 128؟

```yaml
sequence_length: 128
max_prediction_offset: 2
stride: 128
```

$$\text{Block length}=128+2=130$$

مثال لو الـ context length = 4:

```text
Stored sequence: 10 20 30 40 50 60
Model input:     10 20 30 40
Head 1 (+1):     20 30 40 50
Head 2 (+2):     30 40 50 60
```

ده اسمه **Target Shifting**.

$$y_t^{(i)}=x_{t+i}$$

`t` مكان التوكن، `i` رقم الـ head، `x` التوكن الأصلي، `y` التوكن المطلوب توقعه.

**مكانه:** `src/data/dataset.py`

```python
input_ids = sequence[:sequence_length]
targets = torch.stack([
    sequence[offset:offset + sequence_length]
    for offset in range(1, num_heads + 1)
])
```

التوكنين الإضافيين targets فقط، مش input.

## 5. Base NTP Model

```mermaid
flowchart TD
 A[Input: 2 x 128] --> B[GPT-2 Transformer: 2 x 128 x 768]
 B --> C[LM head: 768 to 50257]
 C --> D[Logits: 2 x 128 x 50257]
```

$$[B,T,V]=[2,128,50257]$$

B = batch size، T = sequence length، V = vocabulary size. لكل token عندنا 50,257 score اسمهم logits.

**مكانه:** `src/models/base_ntp.py`

```python
outputs = self.model(
    input_ids=input_ids,
    attention_mask=attention_mask,
    use_cache=False,
    return_dict=True
)
return outputs.logits
```

## 6. Standard MTP Model

احتفظنا بنفس GPT-2 backbone وضفنا prediction head جديدة.

```mermaid
flowchart TD
 A[Input: 2 x 128] --> B[Shared GPT-2: 2 x 128 x 768]
 B --> C[Original head: t+1]
 B --> D[New head: t+2]
 C --> E[Stacked logits: 2 x 2 x 128 x 50257]
 D --> E
```

$$[B,H,T,V]=[2,2,128,50257]$$

H = عدد الـ prediction heads.

**مكانه:** `src/models/standard_mtp.py`

```python
self.additional_heads = nn.ModuleList([
    nn.Linear(768, 50257, bias=False)
])
```

الأرقام ثابتة هنا للتوضيح، التطبيق بيجيبها من الـ model config.

```python
main_logits = self.model.lm_head(hidden_states)
all_logits = [main_logits]
for head in self.additional_heads:
    all_logits.append(head(hidden_states))
return torch.stack(all_logits, dim=1)
```

### ليه الـ parameters زادت؟

$$768\times50257=38,597,376$$
$$124,439,808+38,597,376=163,037,184$$

زيادة 31.02% بسبب الـ auxiliary linear head بدون bias.

## 7. Softmax وCross-Entropy Loss

الـ logits scores مش probabilities. Softmax بتحولها لاحتمالات:

$$P_i=\frac{e^{z_i}}{\sum_j e^{z_j}}$$

$$L=-\ln(P_{correct})$$

| Correct token probability | Loss |
|---:|---:|
| 10% | 2.3026 |
| 50% | 0.6931 |
| 70% | 0.3567 |
| 100% | 0 |

كل ما احتمال الإجابة الصح يزيد، الـ loss يقل.

**مكانه:** `src/training/losses.py`

```python
loss_sum = F.cross_entropy(
    flat_logits, flat_targets,
    ignore_index=-100, reduction="sum"
)
return loss_sum / valid_count.clamp_min(1)
```

PyTorch بيحسب log-softmax والـ cross-entropy داخليًا.

## 8. MTP Weighted Loss

$$L_{MTP}=L_1+\lambda L_2$$

اخترنا lambda = 0.5 لأن المهمة الأساسية توقع التوكن اللي جاي، والـ second head auxiliary task.

مثال قريب من smoke test قبل التدريب:

$$L=4.33+0.5\times20.22=14.44$$

**مكانه:** `src/training/losses.py`

```python
total_loss = sum(weight * loss for weight, loss in zip(head_weights, head_losses))
```

`configs/standard_mtp.yaml`:

```yaml
loss:
  head_weights: [1.0, 0.5]
  ignore_index: -100
```

## 9. Masking

مثال targets: `[20, 30, 40, -100]`. آخر target غير صالح، نحسب متوسط loss لأول 3 فقط.

$$L=\frac{L_1+L_2+L_3}{3}$$

| Mask | وظيفته |
|---|---|
| Attention mask | يحدد input positions الصالحة |
| Loss mask (-100) | يستبعد targets غير صالحة من loss |
| Causal mask | يمنع رؤية التوكنز المستقبلية |

الداتا full sequences بدون padding، لكن اختبرنا masking. **مكانه:** `src/data/dataset.py` و`src/training/losses.py`، والـ causal mask داخل GPT-2.

## 10. إزاي الموديل بيتدرب؟

```mermaid
flowchart TD
 A[Input batch: 2 x 128] --> B[Forward pass]
 B --> C[Calculate loss]
 C --> D[Backward pass: gradients]
 D --> E[Optimizer step after accumulation]
 E --> A
```

معادلة مبسطة لتحديث الأوزان:

$$w_{new}=w_{old}-\eta\nabla L$$

w الوزن، eta learning rate، gradient اتجاه التغيير. إحنا بنستخدم AdamW ومعادلته الفعلية أعقد من المثال.

**مكانه:** `src/training/trainer.py`

```python
loss.backward()
optimizer.step()
optimizer.zero_grad()
```

ده مثال مختصر؛ الكود الفعلي فيه gradient accumulation وclipping.

## 11. كل Hyperparameter معناه إيه؟

`configs/base_ntp.yaml` و`configs/standard_mtp.yaml`:

| Parameter | Value | معناه |
|---|---:|---|
| Epochs | 1 | المرور على training dataset مرة |
| Batch size | 2 | عدد sequences في forward pass |
| Sequence length | 128 | input tokens لكل sequence |
| Gradient accumulation | 8 | تجميع gradients من 8 batches عادةً |
| Learning rate | 0.00005 | حجم تحديث الأوزان |
| Weight decay | 0.01 | Regularization |
| Max gradient norm | 1.0 | الحد من gradients الكبيرة |
| Seed | 42 | يساعد على reproducibility |
| Precision | BF16 | تقليل الذاكرة في العمليات المدعومة |
| Num workers | 0 | تحميل البيانات بدون worker processes إضافية |
| Optimizer | AdamW | تحديث الأوزان |

$$\text{Effective batch size}=2\times8=16$$
$$\text{Batches}=\lceil18778/2\rceil=9389$$
$$\text{Optimizer steps}=\lceil9389/8\rceil=1174$$
$$\text{Input tokens}=18778\times128=2,403,584$$

آخر accumulation group أصغر والـ Trainer بيتعامل معاها.

## 12. Evaluation Metrics

### A. Accuracy

$$Accuracy=\frac{Correct\ predictions}{Total\ valid\ predictions}\times100$$

| Target | I | love | AI | . | It |
|---|---|---|---|---|---|
| Prediction | I | like | AI | . | We |
| Correct? | Yes | No | Yes | Yes | No |

$$Accuracy=3/5\times100=60\%$$

NTP: حوالي 39.13% من 248,448 validation tokens.

**مكانه:** `src/evaluation/metrics.py`

```python
predictions = logits.argmax(dim=-1)
```

### B. Perplexity (PPL)

بتعبر عن عدم يقين الموديل. الأقل أفضل.

$$PPL=e^L$$
$$PPL_{NTP}=e^{3.385965}=29.5465$$
$$PPL_{MTP}=e^{3.426681}=30.7743$$

**مكانه:** `src/evaluation/metrics.py`

```python
perplexity = math.exp(loss)
```

### C. Training Throughput

$$Throughput=\frac{Input\ tokens}{Training\ time}$$
$$2403584/628.677=3823.24\ tokens/s$$

### D. Peak GPU Memory

أكبر GPU memory خصصها PyTorch أثناء التدريب.

$$MiB=Bytes/1024^2$$

**مكان الوقت والذاكرة:** `src/utils/gpu.py` و`src/training/trainer.py`.

## 13. إزاي ضمنا إن المقارنة عادلة؟

وقت evaluation بنستخدم Head 1 فقط في MTP عشان نفس مهمة NTP.

**مكانه:** `src/evaluation/evaluator.py`

```python
if outputs.ndim == 3:
    return outputs
if outputs.ndim == 4:
    return outputs[:, 0, :, :]
```

نفس dataset، tokenizer، seed، pretrained backbone، training-token budget وevaluation code. لكن مش نفس parameters أو compute cost.

## 14. Tests

نجحنا في 11 unit tests.

| File | Tests | وظيفته |
|---|---:|---|
| `test_target_shifting.py` | 3 | صحة targets وsequences |
| `test_masking.py` | 4 | صحة loss وmasking |
| `test_gradient_flow.py` | 4 | gradients وتحديث الأوزان وcausality |

اختبرنا كمان إن Head 1 في MTP بتطلع نفس نتائج NTP قبل التدريب.

## 15. النتائج النهائية ومعناها

| Model | Validation accuracy | Validation perplexity |
|---|---:|---:|
| Pretrained GPT-2 | 30.2977% | 61.8284 |
| NTP | 39.1337% | 29.5465 |
| MTP | 38.8411% | 30.7743 |

| Metric | NTP | MTP | الفرق |
|---|---:|---:|---:|
| Parameters | 124.44M | 163.04M | +31.02% |
| Validation loss | 3.3860 | 3.4267 | +1.20% |
| Perplexity | 29.5465 | 30.7743 | +4.16% |
| Accuracy | 39.13% | 38.84% | -0.29 pp |
| Training time | 628.68s | 721.43s | +14.75% |
| GPU memory | 2560.12 MiB | 3301.78 MiB | +28.97% |
| Tokens/sec | 3823.24 | 3331.71 | -12.86% |

$$\Delta\%=\frac{MTP-NTP}{NTP}\times100$$
$$38.84-39.13=-0.29\ pp$$

**مكانه:** `scripts/compare_models.py`.

الموديلين اتعلموا، لكن Standard MTP كان أغلى في التدريب وأقل شوية في الأداء.

## 16. التحسين المقترح في Phase 2

الـ auxiliary head جديدة initialized randomly، بينما main head متدربة. ممكن نفترض إن auxiliary loss بتأثر سلبًا على التعلم في البداية، لكن ده مش مثبت.

بدل الوزن الثابت:

$$L=L_1+0.5L_2$$

نستخدم وزن متغير:

$$L(t)=L_1+\lambda(t)L_2$$

| Training progress | Standard weight | Proposed weight |
|---|---:|---:|
| 0% | 0.5 | 0.05 |
| 10% | 0.5 | 0.20 |
| 20% | 0.5 | 0.35 |
| 30% | 0.5 | 0.50 |
| 60% | 0.5 | 0.50 |
| 100% | 0.5 | 0.50 |

نبدأ بوزن صغير ونزوده تدريجيًا. الفكرة مستوحاة من Curriculum Learning، ولسه اقتراح مش implementation أو نتائج مثبتة.

## 17. خريطة الكود كاملة

| File | المسؤولية |
|---|---|
| `scripts/download_model.py` | تحميل GPT-2 |
| `scripts/download_dataset.py` | تحميل WikiText-2 |
| `scripts/prepare_data.py` | تجهيز الداتا |
| `src/data/preprocessing.py` | Tokenization and sequences |
| `src/data/dataset.py` | Inputs and shifted targets |
| `src/models/base_ntp.py` | NTP architecture |
| `src/models/standard_mtp.py` | MTP architecture |
| `src/models/factory.py` | اختيار الموديل |
| `src/training/losses.py` | Loss equations |
| `src/training/trainer.py` | Training loop |
| `src/evaluation/metrics.py` | Accuracy, loss and PPL |
| `src/evaluation/evaluator.py` | Validation and testing |
| `src/utils/seed.py` | Reproducibility |
| `src/utils/gpu.py` | GPU memory and timing |
| `scripts/train.py` | تشغيل التدريب |
| `scripts/evaluate.py` | تقييم checkpoint محفوظ |
| `scripts/compare_models.py` | المقارنات والرسومات |
| `configs/*.yaml` | Experimental settings |
| `tests/` | Implementation verification |

---

**الخلاصة:** أخدنا GPT-2 pretrained، وجهزنا WikiText-2، ودربنا NTP وMTP بإضافة head جديدة وweighted loss، وقارنا النتائج تحت نفس ظروف التدريب. دلوقتي بنبحث عن طريقة علمية لتحسين MTP.

**ملحوظة:** أمثلة الكود مختصرة للتوضيح وليست نسخًا حرفية من الملفات. النتائج مبنية على الـ outputs الفعلية اللي ظهرت أثناء الشغل. لسه عندنا single seed، والـ test-set evaluation مؤجل، والتحسين لم يتم تنفيذه. الرسومات التفاعلية في الشرح الأصلي اتحولت إلى Mermaid وجداول وأمثلة ثابتة.
