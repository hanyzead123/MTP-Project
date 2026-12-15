# شرح مشروع Multi-Token Prediction بالكامل — من Phase 1 إلى Bonus

**المادة:** AIE417 / AIE418 — Selected Topics in AI  
**آخر نتائج موثقة:** 12 ديسمبر 2026  
**نوع المستند:** مرجع تقني شامل للفريق، للمراجعة والمناقشة وإعداد البحث النهائي، وليس بديلًا عن ورقة IEEE المطلوبة.

> **مكان الملف:** ضعه في جذر `D:\Project\MTP-Phase2\` وليس داخل `paper/`، حتى تظهر جميع الرسومات الموجودة بالفعل في المشروع عبر الروابط النسبية. الرسومات المعمارية الجديدة موجودة داخل الملف بصيغة Mermaid وتظهر في GitHub أو محرر Markdown يدعم Mermaid. كل صور التجارب الأصلية مرتبطة بنسختي PNG وSVG؛ ليست ملفات صور مرفقة داخل هذا المستند. الأرقام الدقيقة متاحة في ملفات JSON وCSV الأصلية.

## 0. الخلاصة التنفيذية

الفكرة إننا نختبر هل تدريب Language Model على توقع أكثر من Token في نفس الوقت يقدر يحسن قدرته على توقع الـ Next Token. بدأنا من GPT-2 Small pretrained، وبنينا Base NTP وStandard MTP، ثم اكتشفنا أن الـ MTP العادي أقل في الـ accuracy وأعلى في استهلاك الذاكرة. في Phase 2 طورنا Shared Projection MTP (SP-MTP) ثم Gradient-Norm-Aware Shared Projection MTP (GN-SP-MTP). وفي الـ Bonus اختبرنا KV Cache كتحسين مستقل للتوليد، من غير استخدام الـ auxiliary heads أو إعادة التدريب.

| النتيجة الأساسية | القيمة |
|---|---:|
| Phase 1: NTP validation Top-1 | 39.133742% |
| Phase 1: Standard MTP validation Top-1 | 38.841126% |
| Phase 2: GN-SP-MTP mean validation Top-1 | 39.155880% |
| Phase 2: Base NTP mean validation Top-1 | 39.153867% |
| Phase 2: GN-SP-MTP mean test Top-1 | 39.474504% |
| Phase 2: Base NTP mean test Top-1 | 39.478839% |
| Phase 2: Standard MTP mean test Top-1 | 39.165003% |
| GN-SP-MTP مقابل Standard MTP في test Top-1 | +0.309501 نقطة مئوية |
| تقليل إجمالي Parameters مقابل Standard MTP | 23.31% |
| تقليل Auxiliary Parameters | 98.47% |
| Bonus: أكبر median speedup | 4.1804× |
| Bonus: تطابق التوليد FP32 | 300/300 مقارنة |
| Unit tests | 37/37 |
| Phase 2 وBonus: الجداول والرسومات | 19 جدولًا، 37 رسمًا × صيغتين |

**النتيجة العلمية:** التحسين نجح بوضوح مقارنة بـ Standard MTP، وقدم جودة توقع قريبة جدًا من NTP. لكنه لم يثبت تفوقًا موثوقًا على NTP في test Top-1. الـ Bonus نجح في تسريع التوليد في السياقات الطويلة؛ لم يسرع كل الأحمال.

## 1. المطلوب من المشروع وخريطة العمل

حسب ملف التكليف `AIE417_AIE418 Final Project.pdf`، المطلوب في Phase 1 (20 درجة) بناء pipeline قابلة لإعادة التشغيل، NTP وMTP برأسين على الأقل، shifting وmasking وgradient tests، مقارنة عادلة ومقترح تحسين مدعوم بثلاثة مصادر بحثية على الأقل. في Phase 2 (20 درجة) تنفيذ تحسين مبرر، مقارنة النماذج بنفس الضوابط، قياس loss/PPL/accuracy/time/memory ومقياس إضافي، اختباران ablation على الأقل، تقرير بحثي وعرض حي. الـ Bonus (+5) طريقة تسريع inference مختلفة عن MTP وعن التحسين الأساسي؛ درجتان للتنفيذ، درجتان للقياس، درجة للتحليل والـ demo. الورقة تنص على إمكانية الحصول على الدرجة الكاملة حتى مع نتيجة سلبية إذا كان التنفيذ والتحليل سليمين.

```mermaid
flowchart TD
  A[Phase 1: Dataset and GPT-2] --> B[Base NTP]
  A --> C[Standard MTP]
  B --> D[Controlled comparison]
  C --> D
  D --> E[Literature review and hypotheses]
  E --> F[Phase 2: SP-MTP]
  F --> G[Weight sweep and gradient diagnostics]
  G --> H[GN-SP-MTP]
  H --> I[Three seeds and ablations]
  I --> J[Held-out test and final report]
  J --> K[Bonus: KV cache]
  K --> L[Correctness and precision diagnostics]
  L --> M[60 workloads and 300 paired runs]
  M --> N[Paper, repository, demo]
```

المراحل التجريبية انتهت، لكن تجهيز الـ public repository وورقة IEEE (4–6 صفحات دون المراجع)، العرض والمناقشة الحية لم يثبت انتهاؤهم في السجل. الـ Bonus مناسب لنص التكليف لأنه مستقل عن MTP، لكن الدرجة النهائية يحددها المدرس بعد استيفاء باقي المتطلبات.

---

# الجزء الأول — Phase 1: تأسيس المشروع وتنفيذ NTP وMTP

## 2. أساسيات لازم نفهمها

### 2.1 Token وTokenizer وEmbedding

الـ Token وحدة من النص، قد تكون كلمة كاملة أو جزءًا منها أو علامة ترقيم. GPT-2 يستخدم Byte-level BPE، ويحول النص إلى IDs من قاموس حجمه 50,257. ثم Embedding يحول كل ID إلى vector طوله 768. الـ IDs ليست ترتيبًا لمعنى الكلمات. الـ Hidden State هو تمثيل متعلم للسياق عند كل position بعد المرور بطبقات Transformer.

### 2.2 Causal Language Modeling

في NTP المطلوب تقدير احتمال التوكن التالي مشروطًا بكل ما سبقه:

$$p(x_1,\ldots,x_T)=\prod_{t=1}^{T}p(x_t\mid x_{<t})$$

الـ causal attention يمنع الـ position من استخدام أي position بعده. لذلك رغم أننا ندرب على sequence كاملة بشكل متوازٍ، كل تنبؤ يرى الماضي فقط. في التدريب نعرف الـ targets الحقيقية (teacher forcing)، وفي generation نضيف التوكن الذي توقعه النموذج ونكرر.

### 2.3 شكل GPT-2 Small

الـ backbone هو GPT-2 Small (12 طبقة Transformer، hidden size 768، 12 attention heads، context limit 1024). طول التدريب لدينا 128 وليس 1024. عدد attention heads داخل Transformer مختلف تمامًا عن عدد prediction heads في MTP.

```mermaid
flowchart TD
  A[Token IDs B x T] --> B[Token and positional embeddings]
  B --> C[12 causal Transformer blocks]
  C --> D[Final layer normalization]
  D --> H[Hidden states B x T x 768]
  H --> W[LM head: vocabulary projection]
  W --> Z[Logits B x T x 50257]
  Z --> P[Softmax probabilities]
```

كل Transformer block يستخدم causal self-attention وMLP مع residual connections وlayer normalization. معادلة الـ attention المفيدة لفهم الـ Bonus لاحقًا:

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V$$

حيث M هو causal mask (يمنع المواقع المستقبلية)، وQ/K/V ناتجة عن إسقاطات learned للـ hidden vectors. الـ LM head يحول 768 قيمة إلى 50,257 logit، والـ logits قيم قبل softmax. الـ embedding والـ LM head في GPT-2 مربوطان بأوزان مشتركة (weight tying)، لذلك لا نحسب الوزن المشترك مرتين.

## 3. تجهيز البيانات خطوة بخطوة

استخدمنا `Salesforce/wikitext`، configuration `wikitext-2-raw-v1`، official splits، revision `b08601e04326c79dfdd32d625aee71d232d685c3` المسجل في metadata، ومكتبة datasets 5.2.0. النص إنجليزي من WikiText-2. الـ tokenizer هو `openai-community/gpt2` المحفوظ محليًا في `pretrained/gpt2-small`، والـ tokenizer SHA256 المسجل `8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6`.

```mermaid
flowchart TD
  A[Official Train / Validation / Test] --> B[Join text within each split]
  B --> C[GPT-2 BPE tokenizer]
  C --> D[Continuous token IDs]
  D --> E[Window 130, stride 128]
  E --> F[Discard incomplete tail]
  F --> G[Separate NPY files]
  G --> H[Dataset and DataLoader]
  H --> I[Input 128 tokens]
  H --> J[Shifted targets +1 and +2]
```

الملفات المسؤولة: `scripts/download_dataset.py`، `scripts/download_model.py`، `scripts/prepare_data.py`، `src/data/preprocessing.py`، `src/data/dataset.py`، `configs/data.yaml` و`configs/dataset_metadata.json`.

| Split | Raw rows | Token IDs قبل التقطيع | Sequences | شكل ملف NPY | Input/target positions المستخدمة | Tail المستبعدة |
|---|---:|---:|---:|---|---:|---:|
| Train | 36,718 | 2,403,644 | 18,778 | (18778,130) | 2,403,584 | 58 |
| Validation | 3,760 | 248,461 | 1,941 | (1941,130) | 248,448 | 11 |
| Test | 4,358 | 284,614 | 2,223 | (2223,130) | 284,544 | 68 |

الـ tail المستبعدة تقاس بعد نهاية آخر block بطول 130، لذلك ليست مساوية للفرق بين إجمالي التوكنات وعدد input positions. تُجهز كل مجموعة على حدة للحفاظ على الفصل وعدم تسريب نصوص test إلى train. لا نضيف special tokens في هذه الخطوة. الـ stride 128 يعني أن آخر توكنين إضافيين في الصف قد يظهران في بداية الصف التالي، لكن الـ input blocks نفسها غير متداخلة.

### 3.1 هل ندخل sequence واحدة أم اثنتين؟

**واحدة فقط.** نجهز الصف بطول `128+2=130` كي تتوفر targets للرأسين حتى آخر position. NTP يحتاج نظريًا 129 لكننا نستخدم نفس الصفوف المجهزة بطول 130 لضمان المقارنة العادلة، وNTP يأخذ فقط targets offset +1. عدد الـ input tokens ثابت 128 في الحالتين.

```text
Stored row (toy example): A B C D E F
Input length 4:           A B C D
Head 1 target:            B C D E
Head 2 target:            C D E F
```

| Position | Input | Head 1 target | Head 2 target | ما يستطيع رؤيته |
|---:|---|---|---|---|
| 0 | A | B | C | A |
| 1 | B | C | D | A B |
| 2 | C | D | E | A B C |
| 3 | D | E | F | A B C D |

لـ batch حجمه 2، `input_ids` و`attention_mask` شكلهما `[2,128]`، و`targets` شكله `[2,1,128]` في NTP أو `[2,2,128]` في MTP. لا يتم إدخال الـ labels للـ backbone بوصفها سياقًا إضافيًا.

### 3.2 أنواع Masking

| النوع | وظيفته | تطبيقنا |
|---|---|---|
| Causal mask | منع النظر للمستقبل | داخل GPT-2 |
| Attention mask | تحديد input positions الصالحة | كلها 1 لأن blocks كاملة دون padding |
| Loss/target mask | استبعاد targets غير الصالحة | `ignore_index=-100` |

مثال: targets `[20,30,40,-100]` تحسب الـ CE لأول ثلاث قيم فقط. في حالة أن كل labels للرأس غير صالحة، نرجع loss يساوي صفرًا باستخدام denominator آمن. الاختبارات تؤكد أن الـ masked positions لا تولد gradients. الـ attention mask ليس هدفًا للـ loss، والـ loss mask لا يمنع النموذج من رؤية المستقبل؛ هذه وظيفة الـ causal mask.

## 4. Base NTP — الموديل الأول

في `src/models/base_ntp.py` حمّلنا GPT-2 pretrained باستخدام `AutoModelForCausalLM.from_pretrained(..., local_files_only=True)`، ثم استخدمنا الـ logits الأصلي، مع `use_cache=False` أثناء الـ forward. كل الأوزان قابلة للتدريب. عدد المعاملات الفعلي في المشروع 124,439,808.

```mermaid
flowchart LR
  X[Input B x 128] --> G[GPT-2 pretrained trunk]
  G --> H[h B x 128 x 768]
  H --> W[Pretrained LM head W]
  W --> Z[Logits B x 128 x 50257]
  Z --> L[CE against x at t+1]
  L --> U[Backprop and AdamW]
```

$$z_1=Wh,\qquad L_{NTP}=L_1$$

حجم logits ليس حجم الـ parameters؛ هو tensor يتغير مع الـ batch والـ sequence. الـ parameters هي الأوزان القابلة للتعلم.

## 5. Standard MTP — الموديل الثاني

في `src/models/standard_mtp.py` استخدمنا نفس GPT-2 trunk ونفس الرأس الأصلي، وأضفنا `nn.Linear(768,50257,bias=False)` كرأس مستقل يتوقع التوكن عند offset +2. تمت تهيئته normal بمتوسط صفر وstd يساوي `initializer_range=0.02`. يجمع `torch.stack(...,dim=1)` المخرجات في tensor `[B,2,T,V]`. هذا هو التصميم المبسط الخاص بنا وليس نسخة حرفية من كل تفاصيل الأبحاث.

```mermaid
flowchart TD
  X[One input sequence B x T] --> G[Shared GPT-2 trunk]
  G --> H[Hidden state h: 768]
  H --> W[Original LM head W]
  H --> U[New random linear head U]
  W --> Z1[Logits for t+1]
  U --> Z2[Logits for t+2]
  Z1 --> L1[Primary CE L1]
  Z2 --> L2[Auxiliary CE L2]
  L1 --> L[Weighted sum L1 + 0.5 L2]
  L2 --> L
  L --> B[Backprop through both heads and trunk]
```

$$z_1=Wh,\quad z_2=Uh,\quad L=L_1+0.5L_2$$

$$\#U=768\times50257=38,597,376$$

$$\#\text{Standard MTP}=124,439,808+38,597,376=163,037,184$$

الرأس الأول pretrained، الثاني random. كلاهما يشترك في hidden state. وجود رأس إضافي لا يعني أننا نولد توكنين بشكل صحيح تلقائيًا؛ الـ generation متعدد التوكنات يحتاج آلية اقتراح وتحقق مستقلة لم ننفذها. هدف Phase 1 وPhase 2 هو الـ training objective ومقارنة الرأس الرئيسي.

## 6. الـ loss والـ metrics

لكل رأس i، يتم حساب masked cross-entropy على المواقع الصالحة فقط:

$$L_i=-\frac{1}{N_i}\sum_{t\in M_i}\log p_i(x_{t+i}\mid x_{\leq t})$$

في الكود `src/training/losses.py` نسطح logits وtargets، نجمع CE على valid targets، ثم نقسم على عددها. الأوزان `[1.0,0.5]` لا تُقسم على مجموعها؛ هذا weighted sum وليس weighted average. الـ `build_loss` يختار NTP أو MTP حسب اسم الموديل.

| Metric | المعنى | الأفضل |
|---|---|---|
| Loss | متوسط negative log-probability للتوكن الصحيح | أقل |
| PPL | `exp(loss)`، مقياس عدم اليقين وليس نسبة مئوية | أقل |
| Top-1 | argmax يساوي الـ target | أعلى |
| Top-5 | الـ target ضمن أفضل خمسة logits (أضيف في Phase 2) | أعلى |
| Training throughput | input tokens / training seconds | أعلى |
| Peak allocated memory | أكبر GPU memory خصصها PyTorch، بوحدة MiB | أقل |
| Peak reserved memory | أكبر مساحة حجزها allocator، ليست نفسها allocated | حسب السياق |

$$\text{Accuracy}=100\frac{\text{Correct valid tokens}}{\text{All valid tokens}},\qquad PPL=e^{L}$$

مثال: loss = 3.385965 يعطي PPL = 29.546492. Accuracy 39.13% لا تعني أن 39.13% من النصوص كاملة صحيحة، بل من مواضع توقع الـ next token. الفرق 39.13 − 38.84 = 0.29 **نقطة مئوية**، ليس 0.29% relative improvement.

## 7. تدريب النموذجين وإعدادات المقارنة

| Hyperparameter | القيمة | السبب/المعنى |
|---|---|---|
| Backbone | GPT-2 Small pretrained | قابل للتجربة على GPU صغير |
| Fine-tuning | Full | تحديث كل الأوزان |
| Input sequence length / stride | 128 / 128 | تكلفة أقل وبيانات متطابقة |
| Microbatch | 2 | يناسب VRAM |
| Gradient accumulation | 8 | effective batch = 16 عادةً |
| Optimizer | AdamW | تحديث الأوزان مع decoupled weight decay |
| Learning rate | 5e-5 | حجم خطوة التعلم |
| Weight decay | 0.01 | regularization |
| Max grad norm | 1.0 | gradient clipping |
| Epochs | 1 | budget الرسمي |
| Precision | BF16 autocast | عمليات بدقة أقل عند دعمها |
| Seed | 42 | reproducibility |
| Num workers | 0 | تحميل بسيط على Windows |
| Gradient checkpointing | False | الإعداد المسجل |
| Hardware | RTX 4060 Laptop، 8 GB | البيئة المحلية |
| Pilot | 20 steps، 50 eval batches | فحص أولي سريع |

18,778 sequence / 2 = 9,389 microbatch. عدد optimizer steps = ceil(9,389/8) = 1,174. آخر مجموعة أصغر ويعالجها trainer. عدد input positions = 18,778 × 128 = 2,403,584. يتم ضرب متوسط loss في عدد sequences في microbatch، وتجميع gradients، ثم تطبيعها بعدد sequences في المجموعة، وclipping ثم `optimizer.step()` و`zero_grad()`؛ لا ننفذ update بعد كل forward. الـ validation لا يتم فيه backward.

```mermaid
flowchart TD
  A[Seed and local pretrained weights] --> B[Read config and prepare DataLoader]
  B --> C[Forward under BF16 autocast]
  C --> D[Masked weighted CE]
  D --> E[Backward and accumulate]
  E --> F{Accumulation group finished?}
  F -->|No| C
  F -->|Yes| G[Normalize gradients and clip]
  G --> H[AdamW step and zero grad]
  H --> I{Epoch finished?}
  I -->|No| C
  I -->|Yes| J[Validation main head only]
  J --> K[Checkpoint and results JSON]
```

المقارنة عادلة في data/tokenizer/starting-point policy/seed/عدد التوكنات والخطوات وكود التقييم. لا يعني ذلك نفس عدد parameters أو FLOPs أو وقت التنفيذ. لا ندعي أن كل dropout mask متطابق عبر architectures. استخدمنا `src/evaluation/evaluator.py` لاختيار الرأس الأول عند التقييم (`outputs[:,0,:,:]` إذا logits رباعية الأبعاد). نفس أهداف +1 للنموذجين. تحققنا أيضًا من تحميل الـ checkpoints في عملية evaluation مستقلة وإعادة نفس النتائج.

## 8. اختبارات Phase 1

| الملف | العدد | ما تم التأكد منه |
|---|---:|---|
| `tests/test_target_shifting.py` | 3 | targets +1/+2، تجهيز sequences، استبعاد الصف غير المكتمل |
| `tests/test_masking.py` | 4 | ignore_index، weighted CE، zero gradients للمواقع المحجوبة، fully masked head |
| `tests/test_gradient_flow.py` | 4 | وصول gradients للرؤوس والـ backbone، تحديث auxiliary head، causality |
| الإجمالي | 11 | Passed |

قبل التدريب كانت main head في Standard MTP تعطي نتائج نفس pretrained NTP. الاختبارات تحقق وظائف معينة وليست برهانًا على خلو كل الكود من الأخطاء.

## 9. النتائج الفعلية لـ Phase 1

### 9.1 Pilot (20 optimizer steps)

40,960 input positions و12,800 validation positions وseed 42. الـ pretrained loss على هذه العينة 3.921884 (PPL 50.495472؛ Top-1 32.828125%).

| Metric | Base NTP | Standard MTP |
|---|---:|---:|
| Parameters | 124,439,808 | 163,037,184 |
| Validation loss | 3.498004 | 3.711002 |
| PPL | 33.049426 | 40.894764 |
| Top-1 % | 38.179688 | 35.664063 |
| Training seconds | 11.399406 | 12.521870 |
| Tokens/s | 3593.17 | 3271.08 |
| Peak allocated MiB | 2560.118 | 3301.778 |
| Peak reserved MiB | 2824 | 3600 |

### 9.2 Full epoch

الـ pretrained على validation الكاملة: loss 4.124363، PPL 61.828394، Top-1 30.297688%. النتائج التالية هي **أوقات Phase 1 الأصلية** وليست أوقات إعادة تشغيل Phase 2.

| Metric | Base NTP | Standard MTP | الفرق MTP مقابل NTP |
|---|---:|---:|---|
| Total parameters | 124,439,808 | 163,037,184 | +31.02% |
| Validation loss | 3.385965 | 3.426681 | +1.20% |
| PPL | 29.546492 | 30.774332 | +4.16% |
| Top-1 % | 39.133742 | 38.841126 | −0.292617 pp |
| Training time (s) | 628.677211 | 721.427231 | +14.75% |
| Training tokens/s | 3823.24 | 3331.71 | −12.86% |
| Peak allocated (MiB) | 2560.118 | 3301.778 | +28.97% |
| Peak reserved (MiB) | 2824 | 3600 | +27.48% |
| Optimizer steps | 1174 | 1174 | متساوي |
| Training tokens | 2,403,584 | 2,403,584 | متساوي |
| Validation tokens | 248,448 | 248,448 | متساوي |

الموديلان تحسنا على pretrained baseline، لكن Standard MTP خسر في الـ primary task وأضاف 38.6M parameter. فرضيتنا كانت صعوبة التوقع عند +2، وفرق initialization بين الرأسين، واحتمال أن auxiliary gradients تتداخل مع هدف +1. وقتها كانت فرضيات لا نتائج gradient مقاسة.

### 9.3 تجربة إضافية موثقة في PROJECT_LOG.md (ليست الـ baseline الرسمي)

جربنا Base NTP ثلاث epochs من نفس pretrained checkpoint. لا توجد تجربة Standard MTP مماثلة في سجل Phase 1. تم تسجيل النتائج قبل استبعاد الـ temporary outputs من المقارنة الرسمية.

| Metric | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| Training loss | 3.505530 | 3.241735 | 3.096496 |
| Validation loss | 3.385965 | 3.384288 | 3.395785 |
| Validation PPL | 29.546492 | 29.496981 | 29.838077 |
| Validation accuracy % | 39.1337 | 39.2863 | 39.2388 |
| Cumulative optimizer steps | 1174 | 2348 | 3522 |
| Training seconds per epoch | 619.69 | 1126.00 | 644.52 |
| Peak allocated MiB | 2560.12 | 2560.12 | 2560.12 |

التدريب استمر في تحسين train loss، بينما validation loss ساء في epoch 3 (مؤشر محتمل لـ overfitting). قررنا الاحتفاظ بـ epoch واحدة لكل المقارنات الرسمية. لا يعني ذلك أن epoch واحدة مثالية لأي dataset. لم نعد تدريب موديلات Phase 2 لمدة 3 epochs ضمن المسار النهائي.

## 10. الأوراق العلمية في Phase 1 والمقترح الأصلي

راجع الفريق خمس أوراق في `paper/LITERATURE_REVIEW.md`؛ الورقة الأولى أساس فكرة MTP، والثانية عن curriculum، والثالثة عن pretrained adaptation، والرابعة عن ranking، والخامسة لم تكن متحققة في سجل المراجعة وقتها. في قسم المراجع التفصيلي لاحقًا شرح كل واحدة وما نُفذ منها بالفعل. كان المقترح الأول هو زيادة وزن auxiliary تدريجيًا بدل 0.5 الثابت:

$$\lambda(s)=0.05+0.45\min(s/352,1),\qquad L(s)=L_1+\lambda(s)L_2$$

المقترح الأصلي ركز على validation PPL مقارنة بـ Standard MTP. **لم ننفذ هذا الـ ramp في النسخة النهائية**؛ في Phase 2 انتقلنا إلى shared projection ثم adaptive gradient ratio. كان هدف البحث العملي لاحقًا رفع Top-1 مع استمرار قياس PPL. يجب الإفصاح عن تغير التركيز بدل ادعاء أن كل القرارات كانت محددة منذ البداية.

## 11. كل رسومات Phase 1

الرسومات التالية هي المقارنات الأصلية التي ولدها `scripts/compare_models.py`، وليس رسومات جديدة بأرقام مختلفة. في الـ Pilot وفي الـ Full توجد سبعة مقاييس لكل منهما. الروابط إلى SVG مفيدة للبحث والعرض لأن الرسم vector وقابل للتكبير.

### Pilot — 20 خطوة

**دقة الرأس الرئيسي (Top-1)** — [SVG](results/figures/comparison/pilot/accuracy_percent.svg)

![دقة الرأس الرئيسي (Top-1)](results/figures/comparison/pilot/accuracy_percent.png)

**Validation cross-entropy** — [SVG](results/figures/comparison/pilot/validation_loss.svg)

![Validation cross-entropy](results/figures/comparison/pilot/validation_loss.png)

**Perplexity** — [SVG](results/figures/comparison/pilot/perplexity.svg)

![Perplexity](results/figures/comparison/pilot/perplexity.png)

**عدد المعاملات** — [SVG](results/figures/comparison/pilot/parameters.svg)

![عدد المعاملات](results/figures/comparison/pilot/parameters.png)

**زمن التدريب بالثواني** — [SVG](results/figures/comparison/pilot/training_time_seconds.svg)

![زمن التدريب بالثواني](results/figures/comparison/pilot/training_time_seconds.png)

**سرعة التدريب بالتوكن/ثانية** — [SVG](results/figures/comparison/pilot/throughput_tokens_per_second.svg)

![سرعة التدريب بالتوكن/ثانية](results/figures/comparison/pilot/throughput_tokens_per_second.png)

**أقصى ذاكرة GPU مخصصة** — [SVG](results/figures/comparison/pilot/peak_allocated_mib.svg)

![أقصى ذاكرة GPU مخصصة](results/figures/comparison/pilot/peak_allocated_mib.png)

### Full — epoch واحدة

**دقة الرأس الرئيسي (Top-1)** — [SVG](results/figures/comparison/full/accuracy_percent.svg)

![دقة الرأس الرئيسي (Top-1)](results/figures/comparison/full/accuracy_percent.png)

**Validation cross-entropy** — [SVG](results/figures/comparison/full/validation_loss.svg)

![Validation cross-entropy](results/figures/comparison/full/validation_loss.png)

**Perplexity** — [SVG](results/figures/comparison/full/perplexity.svg)

![Perplexity](results/figures/comparison/full/perplexity.png)

**عدد المعاملات** — [SVG](results/figures/comparison/full/parameters.svg)

![عدد المعاملات](results/figures/comparison/full/parameters.png)

**زمن التدريب بالثواني** — [SVG](results/figures/comparison/full/training_time_seconds.svg)

![زمن التدريب بالثواني](results/figures/comparison/full/training_time_seconds.png)

**سرعة التدريب بالتوكن/ثانية** — [SVG](results/figures/comparison/full/throughput_tokens_per_second.svg)

![سرعة التدريب بالتوكن/ثانية](results/figures/comparison/full/throughput_tokens_per_second.png)

**أقصى ذاكرة GPU مخصصة** — [SVG](results/figures/comparison/full/peak_allocated_mib.svg)

![أقصى ذاكرة GPU مخصصة](results/figures/comparison/full/peak_allocated_mib.png)

## 12. Conclusion — Phase 1

أنجزنا dataset pipeline ثابتة، ونموذج NTP ونموذج MTP برأسين مستقلين، وتحققنا من صحة shifting وmasking وgradient flow. في نفس budget حقق NTP 39.133742% مقابل 38.841126% لـ Standard MTP، مع تكلفة 31.02% Parameters إضافية و28.97% ذاكرة أعلى لـ MTP. درسنا الأوراق العلمية 1–4 كمصادر للمقترح، واحتفظنا بالخامسة كمرجع غير متحقق في حينه. تعلمنا أن مجرد إضافة auxiliary task لا يضمن تحسين next-token prediction، وأن الحل يجب أن يكون تغييرًا تقنيًا، وليس فقط زيادة عدد epochs. لذلك دخلنا Phase 2 بهدف تقليل تكلفة الرأس الإضافي والتحكم في تأثيره على الـ backbone. لم نستخدم test split في اختيار التحسين.

---

# الجزء الثاني — Phase 2: تطوير وتحليل Improved MTP

## 13. حفظ Phase 1 وتثبيت الضوابط

احتفظنا بمشروع Phase 1 في `D:\Project\MTP-Project` وعملنا على نسخة منفصلة `D:\Project\MTP-Phase2`، مع إعادة استخدام الـ virtual environment الأصلي. التجارب الكاملة تبدأ من pretrained GPT-2 الأصلي وليس من checkpoints Phase 1 المدربة؛ optimizer جديد، نفس tokenizer والبيانات وطول السياق وbudget. كررنا النماذج الرئيسية باستخدام seeds 42 و123 و2026. إعادة تشغيل NTP وStandard MTP في Phase 2 أعطت نفس نتائج seed 42 التنبؤية، لكن أوقات التدريب اختلفت، لذلك لا نخلط أوقات Phase 1 مع Phase 2 في مقارنة الكفاءة النهائية.

## 14. Step 1 — بناء Shared Projection MTP (SP-MTP)

بدل matrix إضافية كبيرة U بتخرج 50,257 logit لكل hidden state، استخدمنا التحويل A من 768 إلى 768 فقط، ثم نفس LM head W المستخدمة في NTP. الفكرة الأساسية من Gloeckle et al. (2024): مشاركة الـ vocabulary projection. التكييف الخاص بنا: linear transformation بسيط بدل transformer مستقل لكل future head، وتهيئة A إلى Identity بدل random matrix جديدة كبيرة.

```mermaid
flowchart TD
  X[Input B x T] --> G[Shared pretrained GPT-2 trunk]
  G --> H[Final hidden h: 768]
  H --> W1[Apply shared W directly]
  H --> A[Linear A: 768 to 768, identity initialization]
  A --> W2[Apply the same shared W]
  W1 --> Z1[Offset +1 logits]
  W2 --> Z2[Offset +2 logits]
  Z1 --> L1[Primary CE]
  Z2 --> L2[Auxiliary CE]
  L1 --> L[L1 + lambda L2]
  L2 --> L
```

لاحظ أن W1 وW2 في الرسم عمليتان تستخدمان **نفس tensor للأوزان W**، وليستا matrices منفصلتين. رياضيًا:

$$z_1=Wh,\quad z_2=WAh,\quad A_0=I_{768}$$

عند البداية `A(h)=h` لذلك logits للرأسين متساوية. لكن الـ targets مختلفة، وبالتالي loss وgradients مختلفتان. بعد التعلم A لا تظل بالضرورة Identity. لا يوجد bias في A. المعاملات الإضافية `768×768=589,824` فقط. جميع أوزان النموذج قابلة للتدريب.

| Model | Prediction heads | Total parameters | Auxiliary parameters | Shared projection | Adaptive weight |
|---|---:|---:|---:|---|---|
| Base NTP | 1 | 124,439,808 | 0 | — | لا |
| Standard MTP | 2 | 163,037,184 | 38,597,376 | لا | لا |
| SP-MTP | 2 | 125,029,632 | 589,824 | نعم | لا |
| GN-SP-MTP | 2 | 125,029,632 | 589,824 | نعم | نعم |

وفرنا 38,007,552 parameter مقارنة بـ Standard MTP، أي 23.31% من إجمالي النموذج و98.47% من auxiliary parameters. الزيادة على NTP حوالي 0.474% فقط. لا يعني ذلك أن حجم logits انخفض: لا يزال كل رأس ينتج 50,257 logit لكل position، ولا تزال المخرجات stacked `[B,2,T,V]`.

ملفات التنفيذ: `src/models/improved_mtp.py` (كان فارغًا في Phase 1)، `src/models/factory.py`، `src/training/losses.py`، `configs/improved_mtp.yaml`. أضفنا 7 اختبارات: parameter count، output shape، identity initialization، initial head equivalence، auxiliary gradient flow، عدم تحديث future transform من primary loss وحده، causality. الإجمالي أصبح 18 passed.

## 15. Step 2 — تجربة الأوزان الثابتة (20 steps)

اختبرنا مدى حساسية SP-MTP للـ auxiliary coefficient. إذا كانت L2 صعبة جدًا، قد يساعد تقليل وزنها، لكن تقليل الوزن جدًا يجعل الهدف المساعد ضعيفًا. هذه تجربة استكشافية على 40,960 train tokens و12,800 validation tokens، وليس اختيارًا مبنيًا على test.

| Model / auxiliary coefficient | Accuracy (%) | Loss | PPL | Training s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| NTP | 38.1797 | 3.498004 | 33.0494 | 11.40 | 2560.12 |
| Standard MTP 0.50 | 35.6641 | 3.711002 | 40.8948 | 12.52 | 3301.78 |
| SP-MTP 0.50 | 35.8672 | 3.690704 | 40.0731 | 8.37 | 2644.15 |
| SP-MTP 0.30 | 36.8906 | 3.606020 | 36.8192 | 14.25 | 2644.15 |
| SP-MTP 0.10 | 37.8984 | 3.526482 | 34.0041 | 8.06 | 2644.15 |
| SP-MTP 0.05 | 37.8359 | 3.509079 | 33.4175 | 18.67 | 2644.15 |
| SP-MTP 0.01 | 38.1328 | 3.494931 | 32.9480 | 8.19 | 2644.15 |

الوزن 0.01 كان الأقرب إلى NTP في الدقة، مع PPL أقل قليلًا على العينة. الأوقات متغيرة، وهذه العينة تختلف عن validation الكاملة في التجارب التالية؛ لا نقارن القيم المطلقة بينهما باعتبارها learning curve.

## 16. Step 3 — Extended pilot (200 steps)

رفعنا budget إلى 409,600 train tokens و248,448 validation tokens، بنفس seed 42.

| Model | Accuracy (%) | Loss | PPL | Training s |
|---|---:|---:|---:|---:|
| NTP | 38.110993 | 3.474209 | 32.272295 | 112.29 |
| Standard MTP | 37.316863 | 3.585911 | 36.086229 | 91.51 |
| SP-MTP 0.50 | 37.447273 | 3.553399 | 34.931865 | 81.40 |
| SP-MTP 0.10 | 38.077586 | 3.481176 | 32.497927 | 82.59 |
| SP-MTP 0.01 | 38.106968 | 3.474417 | 32.278989 | 82.07 |

SP-MTP 0.01 أصبح خلف NTP بحوالي 10 توقعات صحيحة فقط. لم نعتبر الفرق نجاحًا نهائيًا؛ احتجنا تدريب epoch كاملة وفهم الـ gradients.

## 17. Step 4 — Gradient interference diagnostics

كتبنا `scripts/analyze_gradients.py` لقياس gradients الخاصة بكل loss منفردًا على جميع معاملات GPT-2 المشتركة (124,439,808، بما فيها tied projection). أخذنا 32 training microbatch لكل حالة، في eval mode لإيقاف dropout، قبل التدريب وبعد 200 خطوة. في الحالتين MTP وزن auxiliary = 0.5.

$$g_1=\nabla_\theta L_1,\qquad g_2=\nabla_\theta L_2$$

$$\cos(g_1,g_2)=\frac{g_1\cdot g_2}{\|g_1\|\|g_2\|}$$

إذا كان cosine موجبًا فالـ gradients تميل في اتجاه متوافق محليًا؛ سالبًا يعني وجود مكونات متعارضة؛ قريبًا من الصفر يعني شبه تعامد. الـ conflict rate نسبة الـ batches التي فيها cosine < 0. نسبة الـ norms هي `||g2||/||g1||` والنسبة الموزونة هي `lambda*||g2||/||g1||`. لا نخلط متوسط النسب بنسبة المتوسطات.

| Condition | Mean cosine | Min | Max | Conflict % | Main norm | Aux norm | Mean ratio | Weighted ratio (0.5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard initial | 0.001784 | -0.098099 | 0.037267 | 40.625 | 18.0394 | 43.4235 | 2.4169 | 1.2084 |
| Standard trained | -0.095957 | -0.230483 | -0.010959 | 100 | 4.2579 | 2.4843 | 0.5835 | 0.2917 |
| Shared initial | 0.713271 | 0.552962 | 0.896702 | 0 | 18.0394 | 24.8533 | 1.3842 | 0.6921 |
| Shared trained | 0.676231 | 0.421452 | 0.818562 | 0 | 8.7258 | 9.4727 | 1.0889 | 0.5445 |

الـ auxiliary loss المبدئية كانت 21.3769 لـ Standard و9.1751 لـ Shared، وبعد 200 خطوة 7.3368 و5.7810. بعد 200 خطوة ظهر conflict في 100% من الـ 32 batches المقاسة لـ Standard مقابل 0% لـ Shared. هذا دليل تشخيصي على اختلاف alignment في هذه الحالات وليس إثباتًا أن conflict هو سبب كل انخفاض accuracy، أو أن كل layer تتصرف بنفس الشكل. لا يقيس هذا الـ AdamW update الفعلي.

## 18. Step 5 — Full-epoch static runs

كل تجربة seed 42، 1174 update، 2,403,584 input positions و248,448 validation positions.

| Model | Accuracy (%) | Loss | PPL | Training s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| NTP | 39.133742 | 3.385965 | 29.546492 | 412.88 | 2560.12 |
| Standard MTP | 38.841126 | 3.426681 | 30.774332 | 535.65 | 3301.78 |
| SP-MTP 0.50 | 38.732049 | 3.434113 | 31.003894 | 493.11 | 2644.15 |
| SP-MTP 0.10 | 39.063305 | 3.389845 | 29.661351 | 532.53 | 2644.15 |
| SP-MTP 0.01 | 39.160710 | 3.385565 | 29.534676 | 482.52 | 2644.15 |

الوزن 0.01 تجاوز NTP في seed 42 بفارق 0.026967 pp (67 توكنًا). أما Shared بوزن 0.5 فكانت دقته أسوأ من Standard عند نفس الوزن بعد epoch كاملة. لذلك sharing وحده ليس كافيًا. كررنا NTP وStandard وSP-MTP 0.01 باستخدام seed 123 و2026.

| Model | Mean validation accuracy (%) | SD (pp) | Mean PPL |
|---|---:|---:|---:|
| NTP | 39.153867 | 0.087880 | 29.575859 |
| Standard MTP | 38.848102 | 0.057073 | 30.758675 |
| SP-MTP 0.01 | 39.146756 | 0.063152 | 29.567257 |

SP-MTP تفوق على Standard في الثلاث seeds، لكنه أقل من NTP في المتوسط بـ0.007111 pp. لم ننتقِ seed 42 كدليل تفوق؛ انتقلنا إلى adaptive weighting.

## 19. Step 6 — بناء Gradient-Norm-Aware SP-MTP (GN-SP-MTP)

المشكلة في الوزن الثابت أن loss scale لا يعبر بالضرورة عن gradient scale. قد يكون coefficient صغيرًا ولكن gradient المساعدة كبيرة. اخترنا أن نتحكم في قوة auxiliary gradient بالنسبة إلى primary gradient عند الـ hidden representation المشتركة h.

$$g_1^h=\frac{\partial L_1}{\partial h},\qquad g_2^h=\frac{\partial L_2}{\partial h}$$

$$\lambda=\min\left(\lambda_{max},\frac{\rho\|g_1^h\|}{\|g_2^h\|+\epsilon}\right)$$

$$L=L_1+\operatorname{stopgrad}(\lambda)L_2$$

الإعداد النهائي `rho=0.01` و`lambda_max=0.5` و`epsilon=1e-8`. مثال تعليمي وليس نتيجة تجربة: إذا norm الرئيسية = 2 والمساعدة = 4، فالوزن ≈0.005 لتحقيق weighted ratio ≈0.01. الوزن يتغير حسب الـ microbatch وليس حسب رقم الخطوة فقط. الـ epsilon للحماية من القسمة على صفر والـ cap يمنع coefficient ضخمًا. إذا كانت norm الرئيسية صفرًا يكون الوزن صفرًا؛ إذا كانت norm المساعدة صفرًا فإن تأثيرها صفر مهما كان الوزن.

```mermaid
flowchart TD
  X[Input] --> G[GPT-2 shared trunk]
  G --> H[Final hidden state h]
  H --> W[Shared W, offset +1]
  H --> A[Identity-initialized A]
  A --> W2[Same W, offset +2]
  W --> L1[L1]
  W2 --> L2[L2]
  L1 --> G1[autograd.grad L1 wrt h]
  L2 --> G2[autograd.grad L2 wrt h]
  G1 --> R[Norm ratio with cap and epsilon]
  G2 --> R
  R --> D[Detach adaptive lambda]
  D --> SUM[L1 + lambda L2]
  L1 --> SUM
  L2 --> SUM
  SUM --> B[Backward, accumulation, clipping, AdamW]
```

نستخدم `torch.autograd.grad(...,retain_graph=True,create_graph=False)` مرتين لحساب gradients بالنسبة إلى h، ثم `.detach().float()` وحساب norms. بعد ذلك backward العادي على الـ loss المركبة. لا توجد second-order gradients ولا parameters إضافية. الـ hidden tensor في batch العادي يحتوي 2×128×768=196,608 عنصرًا فقط، بدل قياس gradients على كل 124M parameter داخل كل microbatch. ومع ذلك فإن عمليات backward الإضافية على الرؤوس تزيد الزمن.

الـ bound يخص gradient norms عند h فقط، وليس كل tied embedding parameters أو كامل backbone أو gradients بعد accumulation أو AdamW. نحسب cosine للـ logging، لكن لا يدخل في معادلة اختيار lambda؛ لذا لا نقول إن GN-SP-MTP يزيل conflict أو يجعل cosine موجبًا.

| الملف | التغيير |
|---|---|
| `src/models/improved_mtp.py` | `return_hidden_states=True` اختيارية، ترجع logits وh |
| `src/training/adaptive_loss.py` | حساب L1/L2 وnorms وlambda وcosine والـ weighted ratio |
| `src/training/trainer.py` | مسار adaptive اختياري حسب `training.adaptive_loss.enabled`، مع logging |
| `configs/phase2/adaptive/` | configs للـ pilot والـ full runs والـ matched static |
| `tests/test_adaptive_loss.py` | 7 اختبارات للوزن، cap، zero norms، detach، gradient flow وinvalid ratio |

كان هناك خطأ لصق في ملف tests (`)import pytest`) وتم إصلاحه، واستخدام system Python بالخطأ في محاولة GPU وتم تفعيل الـ venv الصحيحة. هذه أخطاء إعداد وليست فشلًا في النتائج العلمية. اجتاز المشروع 25 اختبارًا بعد الإصلاح. الـ smoke test استخدم 5 steps و10,240 train tokens و2,560 validation tokens، target rho=0.05، متوسط lambda=0.040246325، actual mean ratio=0.049999996، peak memory=2679.53 MiB.

## 20. Step 7 — Adaptive pilots ومقارنة matched static

200 steps وseed 42 وvalidation كاملة. اختبرنا rho=0.01 و0.05 و0.10. هذا الـ rho نسبة gradients وليست نفس قيمة وزن L2 مباشرة.

| Target rho | Mean lambda | Actual mean ratio | Mean hidden cosine | Accuracy (%) | Loss | PPL | Time s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.008253782 | 0.010000 | -0.005541 | 38.152450 | 3.473864 | 32.261164 | 100.48 |
| 0.05 | 0.041480686 | 0.050000 | -0.008746 | 38.100528 | 3.474810 | 32.291700 | 139.29 |
| 0.10 | 0.083396441 | 0.100000 | -0.012171 | 38.078391 | 3.478729 | 32.418482 | 95.46 |

كل adaptive pilots استخدمت 125,029,632 parameter و2679.53 MiB. أفضل rho=0.01 تجاوز NTP بـ0.041457 pp (103 توكنات). لكن متوسط lambda الفعلي 0.008253782 أصغر من static 0.01؛ قد تكون الفائدة بسبب تقليل الوزن لا بسبب ديناميكيته. لذلك شغّلنا control ثابتًا مساويًا للمتوسط بالضبط.

| 200-step matched experiment | Accuracy (%) | Loss | PPL | Time s |
|---|---:|---:|---:|---:|
| Adaptive rho 0.01 | 38.152450 | 3.473864 | 32.261164 | 100.48 |
| Matched static 0.008253782 | 38.127495 | 3.473961 | 32.264304 | 83.47 |
| NTP | 38.110993 | 3.474209 | 32.272295 | 112.29 |
| Static SP-MTP 0.01 | 38.106968 | 3.474417 | 32.278989 | 82.07 |

GN تجاوز matched static بـ62 توقعًا صحيحًا فقط (0.024955 pp). هذا اختبار مفيد للعزل لكنه لا يكفي لإثبات تفوق adaptive على كل الأوزان أو الـ seeds.

## 21. Step 8 — Adaptive full epoch + matched static

استخدمنا rho=0.01 مع epoch كاملة، وحسبنا متوسط الوزن الفعلي للـ seed 42، وهو 0.008474556711441966، ثم دربنا control بنفس المتوسط ثابتًا.

| Full-epoch seed 42 | Accuracy (%) | Loss | PPL | Training s |
|---|---:|---:|---:|---:|
| SP-MTP 0.01 | 39.160710 | 3.385565 | 29.534676 | 482.52 |
| GN-SP-MTP | 39.150245 | 3.385687 | 29.538269 | 554.50 |
| Matched static 0.008474557 | 39.139377 | 3.385609 | 29.535975 | 512.79 |
| NTP | 39.133742 | 3.385965 | 29.546492 | 412.88 |
| Standard MTP | 38.841126 | 3.426681 | 30.774332 | 535.65 |

GN أفضل من matched static في Top-1 بـ27 توكنًا (0.010867 pp)، لكن loss وPPL أسوأ قليلًا وزمن التدريب أعلى. SP-MTP 0.01 أفضل في الثلاث metrics التنبؤية لهذا الـ seed. احتفظنا بالنتيجة المختلطة. ثم كررنا GN باستخدام seeds 123 و2026.

| Seed | Mean lambda | Mean weighted hidden gradient ratio | Mean hidden cosine |
|---|---:|---:|---:|
| 42 | 0.008474557 | 0.009999999 | -0.000969 |
| 123 | 0.008473811 | 0.009999999 | -0.000946 |
| 2026 | 0.008474468 | 0.009999999 | -0.001026 |

نجح adaptive mechanism في التحكم في weighted hidden-state ratio بالقرب من 1%، لكنه لا يثبت أن هذا التحكم وحده يحسن accuracy.

## 22. Step 9 — نتائج Validation النهائية بثلاثة seeds

### Top-1 لكل seed (%)

| Seed | NTP | Standard MTP | SP-MTP | GN-SP-MTP |
|---|---:|---:|---:|---:|
| 42 | 39.133742 | 38.841126 | 39.160710 | 39.150245 |
| 123 | 39.250064 | 38.908343 | 39.201765 | 39.228329 |
| 2026 | 39.077795 | 38.794838 | 39.077795 | 39.089065 |

### المتوسط ± sample standard deviation (n=3)

| Metric | NTP | Standard MTP | SP-MTP | GN-SP-MTP |
|---|---:|---:|---:|---:|
| Top-1 (%) | 39.153867 ± 0.087880 | 38.848102 ± 0.057073 | 39.146756 ± 0.063152 | 39.155880 ± 0.069803 |
| Loss | 3.386958 ± 0.000864 | 3.426169 ± 0.002976 | 3.386667 ± 0.001032 | 3.386801 ± 0.000974 |
| PPL | 29.575859 ± 0.025535 | 30.758675 ± 0.091489 | 29.567257 ± 0.030507 | 29.571204 ± 0.028802 |
| Training time (s) | 417.734 ± 10.332 | 542.052 ± 7.866 | 490.922 ± 9.933 | 563.331 ± 23.122 |
| Training tokens/s | 5756.174 ± 140.469 | 4434.853 ± 63.980 | 4897.387 ± 98.387 | 4271.440 ± 171.915 |
| Peak allocated MiB | 2560.118 | 3301.778 | 2644.153 | 2679.525 |

اختيار GN-SP-MTP كان قبل فتح test split بناء على أعلى mean validation Top-1 رقميًا. الفرق مع NTP +0.002012 pp فقط (حوالي خمسة توكنات في كل validation run)، وpaired SD=0.020732 pp، فوزان وخسارة واحدة. لا ندعي statistical significance. SP-MTP أبسط وأسرع وPPL متوسطه أفضل قليلًا.

## 23. Step 10 — Held-out test وإضافة Top-5

عدلنا `src/evaluation/metrics.py` و`scripts/evaluate.py` لإضافة Top-5، عدد correct tokens، وقت التقييم وthroughput والذاكرة. اختبرنا حساب Top-5 واحترام masking وتجميع metrics في `tests/test_evaluation_metrics.py` (3 اختبارات)، فأصبح الإجمالي 28. تحققنا مستقلاً من GN seed 42 على validation فحصلنا على loss=3.3856866736، PPL=29.5382689020، Top-1=39.1502447192%، Top-5=60.735848%. ثم قيمنا كل 12 checkpoint على test دون تدريب أو tuning جديد: 284,544 valid token لكل run عند step 1174.

### كل نتائج test الفردية

| Model | Seed | Top-1 | Top-5 | Loss | PPL | Correct Top-1 tokens |
|---|---:|---:|---:|---:|---:|---:|
| NTP | 42 | 39.458924 | 60.795870 | 3.373057 | 29.167565 | 112278 |
| NTP | 123 | 39.485282 | 60.800790 | 3.375816 | 29.248144 | 112353 |
| NTP | 2026 | 39.492311 | 60.741748 | 3.374553 | 29.211237 | 112373 |
| Standard MTP | 42 | 39.155631 | 60.425453 | 3.411326 | 30.305406 | 111415 |
| Standard MTP | 123 | 39.163363 | 60.387849 | 3.411698 | 30.316664 | 111437 |
| Standard MTP | 2026 | 39.176015 | 60.312289 | 3.415307 | 30.426285 | 111473 |
| SP-MTP | 42 | 39.451192 | 60.793058 | 3.372566 | 29.153233 | 112256 |
| SP-MTP | 123 | 39.469467 | 60.823985 | 3.375417 | 29.236478 | 112308 |
| SP-MTP | 2026 | 39.470873 | 60.741397 | 3.374502 | 29.209746 | 112312 |
| GN-SP-MTP | 42 | 39.473333 | 60.802547 | 3.372626 | 29.154993 | 112319 |
| GN-SP-MTP | 123 | 39.491608 | 60.807116 | 3.375765 | 29.246651 | 112371 |
| GN-SP-MTP | 2026 | 39.458572 | 60.758617 | 3.374557 | 29.211354 | 112277 |

### Mean ± sample SD عبر ثلاثة seeds

| Metric | NTP | Standard MTP | SP-MTP | GN-SP-MTP |
|---|---:|---:|---:|---:|
| Top-1 (%) | 39.478839 ± 0.017601 | 39.165003 ± 0.010290 | 39.463844 ± 0.010979 | 39.474504 ± 0.016549 |
| Top-5 (%) | 60.779469 ± 0.032760 | 60.375197 ± 0.057633 | 60.786147 ± 0.041726 | 60.789427 ± 0.026779 |
| Loss | 3.374476 ± 0.001381 | 3.412777 ± 0.002199 | 3.374162 ± 0.001456 | 3.374316 ± 0.001583 |
| PPL | 29.208982 ± 0.040337 | 30.349452 ± 0.066778 | 29.199819 ± 0.042501 | 29.204333 ± 0.046231 |
| Eval time (s) | 13.711 ± 0.907 | 17.489 ± 0.347 | 17.531 ± 0.354 | 17.579 ± 0.331 |
| Eval tokens/s | 20815.580 ± 1415.811 | 16274.064 ± 320.373 | 16235.486 ± 330.779 | 16190.387 ± 301.432 |
| Peak allocated MiB | 608.719 | 805.798 | 660.048 | 660.048 |

### Paired differences (نقطة مئوية)

| Split | Candidate vs baseline | Seed 42 | Seed 123 | Seed 2026 | Mean | SD | W/T/L |
|---|---|---:|---:|---:|---:|---:|---|
| Validation | SP vs NTP | +0.026967 | -0.048300 | 0 | -0.007111 | 0.038134 | 1/1/1 |
| Validation | GN vs NTP | +0.016502 | -0.021735 | +0.011270 | +0.002012 | 0.020732 | 2/0/1 |
| Validation | SP vs Standard | +0.319584 | +0.293422 | +0.282957 | +0.298654 | 0.018866 | 3/0/0 |
| Validation | GN vs Standard | +0.309119 | +0.319986 | +0.294227 | +0.307777 | 0.012932 | 3/0/0 |
| Test | SP vs NTP | -0.007732 | -0.015815 | -0.021438 | -0.014995 | 0.006890 | 0/0/3 |
| Test | GN vs NTP | +0.014409 | +0.006326 | -0.033738 | -0.004334 | 0.025783 | 2/0/1 |
| Test | SP vs Standard | +0.295561 | +0.306104 | +0.294858 | +0.298841 | 0.006300 | 3/0/0 |
| Test | GN vs Standard | +0.317701 | +0.328244 | +0.282557 | +0.309501 | 0.023922 | 3/0/0 |

**W/T/L** تعني عدد الفوز/التعادل/الخسارة عبر نفس seed. المتوسط هنا ليس confidence interval أو اختبار significance. الـ Top-5 وevaluation throughput أضيفا بعد التدريب، وليس لدينا مقارنة validation Top-5 لجميع النماذج. الـ evaluator يقيس forward لكل رؤوس MTP ثم يختار main head لحساب metrics، ولذلك سرعته ليست سرعة autoregressive generation التي نقيسها في Bonus.

## 24. Ablation studies — ماذا عزلنا فعليًا؟

| Ablation | المقارنة | ما تعلمناه | حدود الاستنتاج |
|---|---|---|---|
| Architecture عند وزن ثابت | Standard 0.5 مقابل Shared 0.5 | توفير 23.31% total parameters وتحسن gradient alignment في التشخيص | Shared 0.5 لم يحسن accuracy في full epoch؛ architecture وidentity initialization متداخلان |
| Static auxiliary weights | SP 0.50 / 0.30 / 0.10 / 0.05 / 0.01 في pilot، و0.50 / 0.10 / 0.01 full | تقليل auxiliary weight غالبًا يعيد جودة NTP | لا يوجد Standard عند weight=0.01، فلا نعزل sharing عن الوزن الصغير بالكامل |
| Adaptive target ratio | rho 0.01 / 0.05 / 0.10 | 0.01 أفضل pilot | استكشاف seed واحد |
| Matched static | Adaptive مقابل static بمتوسط نفس lambda، في pilot وfull | تحسن طفيف في accuracy مع زيادة الوقت، وloss ليس أفضل دائمًا | seed واحد، متوسط الوزن ليس نفس trajectory |
| Multi-seed | 42 / 123 / 2026 | GN وSP أفضل من Standard باستمرار، NTP قريب جدًا | ثلاثة seeds فقط |

## 25. المقارنة النهائية وما معناها

| Metric | GN مقابل Standard MTP | GN مقابل NTP |
|---|---:|---:|
| Mean test Top-1 | +0.309501 pp | −0.004334 pp |
| Mean test Top-5 | +0.414230 pp | +0.009957 pp |
| Mean test PPL | أقل 3.77% تقريبًا | أقل 0.016% تقريبًا |
| Total parameters | أقل 23.31% | أعلى 0.474% |
| Auxiliary parameters | أقل 98.47% | NTP بلا auxiliary head |
| Peak training allocated memory | أقل 18.85% | أعلى 4.66% |
| Peak evaluation allocated memory | أقل 18.09% | أعلى 8.43% |
| Mean training time | أعلى 3.93% | أعلى 34.85% |

يعني GN خلف NTP في test Top-1 بما يقارب 12.3 توقعًا صحيحًا من 284,544 في المتوسط، رغم فوزه في seed 42 و123. لا يصح القول إننا تفوقنا على NTP. أقوى إنجاز هو التحسن المتكرر على Standard مع تقليل parameters والذاكرة، بينما SP-MTP يظل اختيارًا عمليًا أرخص من GN إذا كان الهدف الكفاءة؛ زمنه أقل من Standard بحوالي 9.43%، وأفضل PPL متوسط في test. لا يوجد اختبار non-inferiority أو equivalence، فنقول إن الأرقام متقاربة وصفيًا وليس تكافؤًا مثبتًا.

## 26. كل رسومات Phase 2 (19 رسمًا)

تم توليدها بأمر `python -m scripts.generate_final_report` من JSON الموجودة، دون تدريب أو evaluation إضافي. الـ error bars في مقارنات المتوسط هي sample SD حيث تنطبق، وليست CI. الـ ablation وgradient plots تخص seed 42، بينما نتائج النماذج الرئيسية ثلاث seeds. كل الروابط أدناه تشير إلى الرسومات الأصلية داخل `results/figures/phase2/final/`.

### 01 — متوسط Validation Top-1

![متوسط Validation Top-1](results/figures/phase2/final/01_validation_accuracy.png)

GN أعلى رقميًا بفارق صغير جدًا عن NTP. [SVG](results/figures/phase2/final/01_validation_accuracy.svg)

### 02 — متوسط Test Top-1

![متوسط Test Top-1](results/figures/phase2/final/02_test_accuracy.png)

NTP أعلى قليلًا من GN، وكلاهما أعلى من Standard. [SVG](results/figures/phase2/final/02_test_accuracy.svg)

### 03 — متوسط Test Top-5

![متوسط Test Top-5](results/figures/phase2/final/03_test_top5_accuracy.png)

GN الأعلى رقميًا؛ الفارق عن NTP صغير. [SVG](results/figures/phase2/final/03_test_top5_accuracy.svg)

### 04 — Test perplexity

![Test perplexity](results/figures/phase2/final/04_test_perplexity.png)

SP الأقل، ثم GN، ثم NTP، وStandard الأعلى. [SVG](results/figures/phase2/final/04_test_perplexity.svg)

### 05 — Test cross-entropy

![Test cross-entropy](results/figures/phase2/final/05_test_loss.png)

التحسين يقلل loss عن Standard. [SVG](results/figures/phase2/final/05_test_loss.svg)

### 06 — Total parameters

![Total parameters](results/figures/phase2/final/06_parameter_comparison.png)

الرأس المستقل يكلف 38.6M إضافية. [SVG](results/figures/phase2/final/06_parameter_comparison.svg)

### 07 — Auxiliary parameters

![Auxiliary parameters](results/figures/phase2/final/07_auxiliary_parameters.png)

589,824 مقابل 38,597,376. [SVG](results/figures/phase2/final/07_auxiliary_parameters.svg)

### 08 — Peak training memory

![Peak training memory](results/figures/phase2/final/08_training_gpu_memory.png)

Shared أقل من Standard؛ GN أعلى قليلًا من SP. [SVG](results/figures/phase2/final/08_training_gpu_memory.svg)

### 09 — Training time

![Training time](results/figures/phase2/final/09_training_time.png)

GN لديه تكلفة gradient diagnostics إضافية. [SVG](results/figures/phase2/final/09_training_time.svg)

### 10 — Training throughput

![Training throughput](results/figures/phase2/final/10_training_throughput.png)

NTP أسرع في هذا التدريب؛ SP أسرع من Standard. [SVG](results/figures/phase2/final/10_training_throughput.svg)

### 11 — Evaluation memory

![Evaluation memory](results/figures/phase2/final/11_evaluation_gpu_memory.png)

GN وSP أقل من Standard وأعلى من NTP. [SVG](results/figures/phase2/final/11_evaluation_gpu_memory.svg)

### 12 — Evaluation throughput

![Evaluation throughput](results/figures/phase2/final/12_evaluation_throughput.png)

ليس generation throughput؛ يشمل forward والمقاييس. [SVG](results/figures/phase2/final/12_evaluation_throughput.svg)

### 13 — Paired validation differences

![Paired validation differences](results/figures/phase2/final/13_paired_validation_accuracy.png)

الفروق الصغيرة حول خط الصفر لا تتكرر دائمًا. [SVG](results/figures/phase2/final/13_paired_validation_accuracy.svg)

### 14 — Paired test differences

![Paired test differences](results/figures/phase2/final/14_paired_test_accuracy.png)

تحسن Standard واضح، أما NTP فلا يوجد تفوق ثابت. [SVG](results/figures/phase2/final/14_paired_test_accuracy.svg)

### 15 — Static weight sensitivity

![Static weight sensitivity](results/figures/phase2/final/15_auxiliary_weight_sensitivity.png)

قارن الأوزان داخل نفس budget؛ منحنى pilot وfull ليس learning curve. [SVG](results/figures/phase2/final/15_auxiliary_weight_sensitivity.svg)

### 16 — Gradient cosine

![Gradient cosine](results/figures/phase2/final/16_gradient_cosine_similarity.png)

Shared أكثر alignment في الحالات المقاسة. [SVG](results/figures/phase2/final/16_gradient_cosine_similarity.svg)

### 17 — Gradient conflict rate

![Gradient conflict rate](results/figures/phase2/final/17_gradient_conflict_rate.png)

Standard trained: 100% مقابل Shared: 0% في العينة. [SVG](results/figures/phase2/final/17_gradient_conflict_rate.svg)

### 18 — Full-epoch ablations

![Full-epoch ablations](results/figures/phase2/final/18_full_epoch_ablation.png)

نتائج seed 42 بما فيها matched static. [SVG](results/figures/phase2/final/18_full_epoch_ablation.svg)

### 19 — Adaptive ratio sensitivity

![Adaptive ratio sensitivity](results/figures/phase2/final/19_adaptive_ratio_sensitivity.png)

rho 0.01 أفضل pilot بين القيم المختبرة. [SVG](results/figures/phase2/final/19_adaptive_ratio_sensitivity.svg)

## 27. ملفات Phase 2 ومصادر الأرقام

| الملف أو المجلد | الوظيفة |
|---|---|
| `configs/phase2/extended_pilot/` | تجارب 200 steps |
| `configs/phase2/full_epoch/` | NTP وStandard وSP (seed 42، ومجلدات seeds 123/2026) |
| `configs/phase2/adaptive/` | Adaptive pilot/full وmatched controls |
| `results/metrics/phase2/extended_pilot/` | نتائج pilot |
| `results/metrics/phase2/full_epoch/` | نتائج full epoch |
| `results/metrics/phase2/gradient_analysis/` | `summary.json` و`per_batch.csv` لكل condition |
| `results/metrics/phase2/adaptive/` | Adaptive smoke/pilot/matched |
| `results/metrics/phase2/adaptive_full/` | Adaptive full وmatched |
| [final_candidate_summary.json](results/metrics/phase2/final_candidate_summary.json) | validation/training عبر seeds |
| [test_summary.json](results/metrics/phase2/final_test/test_summary.json) | test aggregate وindividual runs |
| [test_runs.csv](results/metrics/phase2/final_test/test_runs.csv) | كل test runs |
| [FINAL_RESULTS.md](results/metrics/phase2/final_report/FINAL_RESULTS.md) | التقرير المولد |

كل جداول التقرير الـ 12:

- [main_results.csv](results/metrics/phase2/final_report/main_results.csv)
- [validation_summary.csv](results/metrics/phase2/final_report/validation_summary.csv)
- [test_summary.csv](results/metrics/phase2/final_report/test_summary.csv)
- [training_efficiency.csv](results/metrics/phase2/final_report/training_efficiency.csv)
- [evaluation_efficiency.csv](results/metrics/phase2/final_report/evaluation_efficiency.csv)
- [architecture_comparison.csv](results/metrics/phase2/final_report/architecture_comparison.csv)
- [individual_seed_results.csv](results/metrics/phase2/final_report/individual_seed_results.csv)
- [paired_differences.csv](results/metrics/phase2/final_report/paired_differences.csv)
- [full_epoch_ablation.csv](results/metrics/phase2/final_report/full_epoch_ablation.csv)
- [pilot_ablation.csv](results/metrics/phase2/final_report/pilot_ablation.csv)
- [gradient_analysis.csv](results/metrics/phase2/final_report/gradient_analysis.csv)
- [adaptive_statistics.csv](results/metrics/phase2/final_report/adaptive_statistics.csv)

الـ `nan` في بعض حقول تقرير ablation الخاصة بالـ adaptive statistics عند NTP/static تعني أنها غير متاحة/لا تنطبق، وليست loss فاشلة. لا نعيد التدريب لمجرد توليد التقرير.

## 28. Conclusion — Phase 2

استخدمنا shared projection من إلهام الورقة الأولى، وتحكمنا في قوة auxiliary task من إلهام curriculum وpretrained adaptation وgradient balancing. أضفنا identity transform وgradient-norm ratio خاصين بتطبيقنا. لم ننفذ curriculum ramp أو TOP أو Soft-MTP أو GradNorm حرفيًا. وصلنا إلى 125.03M parameter بدل 163.04M، وتحسن GN-SP-MTP على Standard في test Top-1 بـ0.309501 pp ومتوسط test PPL أقل 3.77%. نجح التحكم في gradient ratio عند 0.01. لكننا لم نثبت تفوقًا موثوقًا على NTP، والـ adaptive نفسه زاد وقت التدريب، ومقارنته مع matched static مختلطة. هذه ليست نتيجة فشل للمشروع؛ بل إجابة علمية مدعومة بالتجارب والـ ablations. القيود: dataset واحدة وbackbone واحد وepoch واحدة وثلاثة seeds، وعدم وجود فصل كامل بين أثر identity initialization والـ sharing والوزن الصغير. نحتفظ بالنموذج المختار قبل test ولا نعيد الاختيار بناء عليه.

---

# الجزء الثالث — شرح الأوراق البحثية وما أخذناه منها

## 29. Paper 1 — Better & Faster Large Language Models via Multi-token Prediction

**Fabian Gloeckle et al.، ICML 2024.** [صفحة النشر](https://proceedings.mlr.press/v235/gloeckle24a.html) · [arXiv](https://arxiv.org/abs/2404.19737) · [PDF](https://arxiv.org/pdf/2404.19737).

المشكلة: تدريب NTP فقط يشرف على أقرب token، بينما بعض المهام مثل البرمجة تتطلب تعلم علاقات أطول. الورقة تستخدم shared transformer trunk، transformations مختلفة للرؤوس المستقبلية، وshared vocabulary projection. الـ loss مجموع توقعات offsets مختلفة. تقترح أيضًا طريقة أكثر كفاءة في حساب gradients بدون الاحتفاظ بكل logits الضخمة في نفس الوقت، وتوضح إمكانية self-speculative decoding، حيث تقترح الرؤوس tokens ويتم التحقق منها بالرأس الرئيسي. في نتائجهم، نماذج 13B حسنت حل HumanEval وMBPP بنسبة نسبية 12% و17%، والنماذج التي تتوقع أربعة tokens حققت تسريع inference يصل إلى 3× في إعدادهم. هذه نتائجهم وليست نتائجنا.

**ما أخذناه:** في Phase 1 فكرة multiple offsets وCE لكل head؛ في Phase 2 مشاركة W وإضافة transform خفيف A. **ما لم نأخذه:** transformer layers مستقلة لكل رأس، memory-efficient training implementation الأصلية، وself-speculative decoding. اخترنا linear 768×768 وidentity initialization بما يناسب GPT-2 Small والـ GPU. دليلنا الحقيقي على فائدتها هو عدد parameters والذاكرة ونتائج ablation، لا نتائج نماذج 13B.

## 30. Paper 2 — Pre-Training Curriculum for Multi-Token Prediction in Language Models

**Ansar Aynetdinov وAlan Akbik، ACL 2025.** [ACL Anthology](https://aclanthology.org/2025.acl-long.1243/) · [arXiv](https://arxiv.org/abs/2505.22757) · [HTML](https://arxiv.org/html/2505.22757v1).

تتناول الورقة صعوبة MTP للنماذج الصغيرة. في forward curriculum يبدأ النموذج بـ NTP ثم تُضاف future offsets تدريجيًا، وفي reverse curriculum يبدأ بكل الرؤوس ثم تُزال تدريجيًا. مثال three heads: أول ثلث training steps رأس واحد، ثم رأسان، ثم ثلاثة. والعكس في reverse. وفق المراجعة، forward يساعد جودة الرأس الأساسي مع الحفاظ على self-speculative decoding؛ reverse يقدم نتائج أقوى في بعض مقاييس الرأس الأساسي لكنه يفقد فائدة decoding. هذا على pretraining وليس نفس fine-tuning الخاص بنا.

**ما أخذناه:** فكرة أن auxiliary supervision تحتاج تنظيمًا بدل تفعيل وزن كبير طوال التدريب. اقترحنا ramp في Phase 1، ثم فعليًا نفذنا weight sweeps، وفي Phase 2 adaptive weighting يضبط gradient contribution. **ما لم نأخذه:** لا forward/reverse head activation ولا ramp الأصلي المقترح؛ الرأسان نشطان والـ lambda ديناميكية حسب gradient norms. لا نقول إن rho=0.01 من الورقة؛ هذه قيمة اخترناها تجريبيًا.

## 31. Paper 3 — On Multi-Token Prediction for Efficient LLM Inference

**Somesh Mehra وJavier Alonso Garcia وLukas Mauch، 2025.** [arXiv](https://arxiv.org/abs/2502.09419) · [HTML](https://arxiv.org/html/2502.09419v1).

كيف نكيف NTP pretrained ليقدر يتوقع token أبعد؟ إذا أردنا احتمال التوكن الثاني v من NTP يمكن نظريًا marginalize على التوكن الأول u:

$$p(x_{t+2}=v\mid c)=\sum_{u\in V}p(u\mid c)p(v\mid c,u)$$

هذا مختلف عن توقع توكنين مستقلين، وقد يكون مكلفًا إذا طبقناه على كل القاموس. الورقة تستكشف numerical marginalization وadapting pretrained representations مع prediction heads، وتبين أن frozen representations متخصصة في التوكن التالي، وأن joint adaptation يساعد لكنه لا يغلق كل الفجوة مقارنة بالمقاربة المرجعية.

**ما أخذناه:** تفسير محتمل لصعوبة الرأس العشوائي عند استخدام pretrained NTP، وإلهام إعادة استخدام الـ LM head الأصلي بدل matrix مستقلة ضخمة، والبحث في gradient interference. **ما لم نأخذه:** marginalization أو نفس تصميم head أو inference algorithm. لا ننسب proof of representation mismatch إلى تجربتنا؛ قمنا بقياس gradients/loss فقط.

## 32. Paper 4 — Predicting the Order of Upcoming Tokens Improves Language Modeling

**Zayd M. K. Zuhri وErland Hilman Fuadi وAlham Fikri Aji، 2025، مراجعة فبراير 2026.** [arXiv v2](https://arxiv.org/abs/2508.19228v2) · [HTML](https://arxiv.org/html/2508.19228v2).

تطرح الورقة Token Order Prediction (TOP): بدلاً من إجبار head على توقع exact token عند offset معين، يتعلم ترتيب التوكنات القادمة حسب قربها في future window، باستخدام head وlearning-to-rank objective بجانب NTP. يمكن كتابة الفكرة بصورة مبسطة `L = L_NTP + alpha L_rank` (ليست معادلة الورقة التفصيلية). وفق المراجعة قارنت نماذج 340M و1.8B و7B، ووجدت أداءً عامًا أفضل في عدة NLP benchmarks وmath/code وبعض المهام التركيبية.

**ما أخذناه:** دعم فرضية أن auxiliary task الصعبة قد تكون غير مناسبة لموديل صغير، وبالتالي دراسة وزنها وتأثيرها. **ما لم نأخذه:** ranking objective أو TOP head؛ احتفظنا بـ exact offsets +1/+2 حتى نلبي تعريف MTP المطلوب في التكليف. هذه ورقة خلفية، وليست تنفيذًا مباشرًا في المشروع.

## 33. Paper 5 — Multi-Token Prediction Done Right

**Jayden Teoh، MIT، arXiv:2610.38331v2، 23 نوفمبر 2026.** [arXiv](https://arxiv.org/abs/2610.38331) · [PDF](https://arxiv.org/pdf/2610.38331) · [الكود المشار إليه في الورقة](https://github.com/JaydenTeoh/Soft-MTP).

في سجل Phase 1 لم يكن رابط الورقة متحققًا؛ لكن النسخة المحلية في `MTP-Phase1-Review.zip` موجودة، وجرى الاطلاع على ملخصها أثناء إعداد هذا المستند. تشرح Soft-MTP: تحليل MTP cross-entropy gradient إلى KL self-distillation component وresidual component منخفض signal-to-noise. الـ KL يجعل future distribution أقرب إلى NTP distribution المناسبة، والـ residual قد يتداخل مع التعلم. تستخدم الورقة shared output projection وstraight-through gradient routing لاستعادة KL gradient من CE gradients دون حساب KL على vocabulary logits كاملة بصورة صريحة. بحسب ملخص الورقة، أبلغت عن نتائج إيجابية من 167M إلى 1.2B parameters، وتحسينات في NTP perplexity وspeculative decoding وبعض downstream metrics.

**ما أخذناه فعليًا:** لم نستخدم Soft-MTP في التنفيذ النهائي ولم نعتمد نتائجها لاختيار hyperparameters. هي related work مفيدة بعد اكتمال التجارب؛ تشترك مع موضوعنا في gradient interference وshared projection، لكن منهجها مختلف جذريًا. نحن نضرب L2 في detached scalar based on norm ratio؛ لا نفصل gradient إلى KL/residual، ولا نطبق straight-through routing. لا نخلط بين تشابه الموضوع وإعادة تنفيذ الخوارزمية.

## 34. Paper 6 — Adapting Auxiliary Losses Using Gradient Similarity

**Yunshu Du et al.، 2018.** [arXiv](https://arxiv.org/abs/1812.02224).

تدرس كيفية استخدام اتجاه gradient للهدف المساعد مقارنة بالرئيسي، بحيث يساعد auxiliary task عندما يكون مفيدًا بدل أن يتداخل مع التقدم في المهمة الرئيسية. الـ cosine similarity مؤشر محلي لتوافق الاتجاهين.

**ما أخذناه:** حساب cosine وnegative-cosine conflict rate في `scripts/analyze_gradients.py` ومتابعة cosine في adaptive statistics. **ما لم نأخذه:** cosine-based gating كمعادلة التدريب النهائية. GN-SP-MTP يختار lambda من الـ norms، لا من إشارة cosine.

## 35. Paper 7 — GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks

**Zhao Chen وVijay Badrinarayanan وChen-Yu Lee وAndrew Rabinovich، ICML 2018.** [PMLR](https://proceedings.mlr.press/v80/chen18a.html) · [arXiv](https://arxiv.org/abs/1711.02257).

GradNorm يوازن مهام multitask training باستخدام gradient magnitudes ومعدلات التعلم النسبية، وتحديث أوزان المهام لتحقيق مستويات gradient مستهدفة. الهدف ألا تطغى مهمة على أخرى لمجرد اختلاف loss scales.

**علاقتها بمشروعنا:** مرجع داعم لـ norm-based balancing، أضيف في توثيق Phase 2، وليس هناك دليل أننا اعتمدنا الورقة نفسها قبل كتابة الخوارزمية. في تطبيقنا primary weight ثابت 1، ونستخدم ratio مغلق بسيط وdetach على hidden state، ولا ندرب task weights بهدف GradNorm الأصلي. لا نكتب أننا طبقنا GradNorm حرفيًا.

## 36. مراجع الـ Bonus والأساس التقني

- [Attention Is All You Need — Vaswani et al. 2017](https://arxiv.org/abs/1706.03762): المرجع الأساسي لفهم scaled dot-product attention وQ/K/V وcausal masking. ليس مصدرًا لادعاء أننا اخترعنا KV caching.
- [Hugging Face Transformers — KV cache strategies](https://huggingface.co/docs/transformers/kv_cache): مرجع تقني لـ DynamicCache والفرق بين caching strategies؛ الـ API الفعلية تحققنا منها بالتجربة المحلية، لأن إصدار المكتبة قد يختلف عن أمثلة الوثائق.
- [Hugging Face GPT-2](https://huggingface.co/openai-community/gpt2): backbone/tokenizer المستعمل.
- [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext): البيانات الأصلية.

المراجع الأربعة السابقة هنا مصادر تفسيرية وتوثيق implementation، وليست دليلًا على قراءة بحث جديد قبل اختيار الـ Bonus. لا نضيف رقمًا من benchmark خارجي إلى نتائجنا. الورقة الأصلية ومراجعة الأدبيات وملفات التجارب هي المرجع للادعاءات البحثية.

| المرجع | Phase 1 | Phase 2 | Bonus | درجة الاستخدام |
|---|---|---|---|---|
| Gloeckle et al. | MTP offsets | Shared projection | لا | إلهام معماري مباشر |
| Aynetdinov & Akbik | Curriculum proposal | Weight sweep وadaptive supervision | لا | إلهام لا نقل حرفي |
| Mehra et al. | Pretrained adaptation | إعادة استخدام W وتحليل صعوبة الرأس | لا | دعم التصميم |
| Zuhri et al. | Literature review | Auxiliary difficulty | لا | خلفية فقط |
| Teoh | قراءة مرشحة | Related work لاحقة | لا | Soft-MTP لم ينفذ |
| Du et al. | — | Cosine/conflict diagnostic | لا | إلهام للتحليل |
| Chen et al. | — | دعم norm balancing | لا | مرجع مرتبط، ليس GradNorm كاملًا |
| Transformer/HF docs | فهم GPT-2 | نفس backbone | DynamicCache | أساس تقني وإعادة استخدام |

---

# الجزء الرابع — Bonus: KV Cache Inference Optimization

## 37. لماذا اخترنا KV Cache؟

التكليف (صفحة 4) يسمح بطريقة تسريع مستقلة عن MTP ولا تعتمد على prediction heads الإضافية. اخترنا إعادة استخدام attention keys/values أثناء autoregressive generation. هذا تحسين inference وليس تحسين training objective أو architecture Phase 2. نستخدم نفس أوزان checkpoint قبل وبعد التفعيل، ونقارن `use_cache=False` بـ `use_cache=True` باستخدام نفس primary GPT-2 predictor. لا نغير ملفات `src/models/` ولا نعيد التدريب.

### 37.1 كيف يعمل بدون Cache؟

```mermaid
flowchart LR
  P[Prompt A B C] --> F1[Forward A B C]
  F1 --> D[Predict D]
  D --> F2[Forward A B C D]
  F2 --> E[Predict E]
  E --> F3[Forward A B C D E]
  F3 --> F[Predict F]
```

في كل خطوة نعيد حساب hidden states وQ/K/V للـ sequence الكاملة. الاستفادة من parallelism جيدة ولكن العمل يتكرر. مع causal mask تمثيل position قديم لا يعتمد على tokens الجديدة، فيمكن حفظ K/V الخاصة به.

### 37.2 كيف يعمل مع Cache؟

```mermaid
flowchart TD
  P[Prompt A B C] --> F[Prefill: compute Q K V]
  F --> C[DynamicCache: K and V per layer]
  F --> D[Predict D]
  D --> N[Decode only token D]
  C --> N
  N --> U[Append new K and V]
  U --> C2[Updated cache]
  N --> E[Predict E]
  E --> N2[Decode only token E]
  C2 --> N2
  N2 --> O[Predict F and update cache]
```

في prefill نعالج prompt كاملة. بعد ذلك نعالج آخر token فقط، لكن query الجديدة تنتبه إلى كل K/V القديمة والجديدة. لا نخزن الـ queries لأنها لا تحتاج إعادة استخدامها للتوكن التالي. في كل transformer layer نخزن K/V، وليس final logits فقط. نفس position IDs والـ attention mask المنطقية للـ context الكامل، ونفس LM head. في كل forward يخرج token واحد بالـ argmax. لا توجد speculative verification ولا استخدام لـ MTP head 2.

### 37.3 حساب العمل المتكرر والذاكرة النظرية

إذا كان P عدد prompt tokens وG عدد التوكنات المطلوب توليدها وB batch size (هنا 1):

$$N_{uncached}=B\left(GP+\frac{G(G-1)}2\right)$$

$$N_{cached}=B(P+G-1)$$

لأن الخطوة الأولى تعالج P، ثم G−1 خطوات token واحد. عدد forward calls يظل G في الوضعين. الـ final cache length هو P+G−1، لأن آخر token متولد لم يدخل forward آخر بعد. هذا مقياس processed input positions وليس FLOPs أو عدد attention score operations؛ لا يلغي قراءة K/V القديمة.

| Workload P/G | Uncached positions | Cached positions | Reduction |
|---|---:|---:|---:|
| 128/64 | 10,208 | 191 | 98.1289% |
| 768/128 | 106,432 | 895 | 99.1591% |

الحجم النظري للـ KV tensors تقريبًا `2 × layers × B × context_length × hidden_size × bytes_per_element` في GPT-2 دون overhead. عند 12 layers و895 position و768 hidden وFP32 (4 bytes)، نحو 62.93 MiB من K/V نفسها. هذا لا يساوي بالضرورة فرق peak allocated memory بين المسارين، لأن uncached لديه intermediates مؤقتة أيضًا، ولأن allocator والـ cache قد يخصصان tensors إضافية.

## 38. Step 1 — التحقق من البيئة والـ API

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop، 8 GB |
| Python | 3.13.5 |
| PyTorch | 2.14.1+cu126 |
| Transformers | 5.24.1 |
| CUDA | 12.6 |
| BF16 | supported |
| Checkpoints | كل الأربعة موجودة، seed 42، global_step 1174 |

وجدنا أن GPT-2 في الإصدار المثبت يستقبل `cache=` وليس الاعتماد على `past_key_values=` القديم. المخرجات تحتوي `outputs.cache` من نوع `DynamicCache`. أيضًا `logits_to_keep=1` يسمح بحساب logits لآخر position فقط؛ استخدمناه في الحالتين لعزل تأثير caching وعدم خلطه بتحسين vocabulary projection آخر.

اختبرنا prompt من 7 tokens في FP32، وحصلنا على:

| Check | Actual |
|---|---|
| Logits shape | [1,1,50257] |
| Cache length after prefill | 7 |
| Cache type | DynamicCache |
| Cached / uncached prediction | 632 / 632 |
| Maximum absolute logit difference | 0.00006103515625 |
| Mean absolute difference | 0.0000079201054 |
| Prediction match | True |
| allclose (atol=rtol=1e-4) | True |

هذا اختبار خطوة واحدة على pretrained model؛ ليس برهانًا لكل sequence. ثم نفذنا generation engine واختبرناه على checkpoints المدربة.

## 39. Step 2 — التنفيذ في `bonus/kv_cache.py`

الخوارزمية التالية pseudocode للتوضيح، والملف الفعلي يحتوي validation للمدخلات وقياسات الزمن والذاكرة:

```python
cache = None
generated = input_ids.clone()
for step in range(max_new_tokens):
    current = generated[:, -1:] if use_cache and step > 0 else generated
    outputs = model(input_ids=current,
                    attention_mask=torch.ones_like(generated),
                    cache=cache, use_cache=use_cache,
                    logits_to_keep=1, return_dict=True)
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    if use_cache:
        cache = outputs.cache
    generated = torch.cat([generated, next_token], dim=1)
```

الدالة `greedy_generate` تعمل في `torch.inference_mode()` وmodel.eval()، تستعمل synchronize قبل/بعد التوقيت وعلى أول token لقياس TTFT، وreset للـ peak memory. تسجل forward calls وprocessed_token_positions وfinal_cache_length، وتدعم FP32 وBF16 autocast. عند تجربة native BF16 نحول نسخة مؤقتة من النموذج إلى BF16 على GPU ثم نوقف autocast ونصحح metadata الخاصة بالدقة. لا نحفظ الأوزان المحولة فوق checkpoint الأصلي. التوليد fixed-length greedy، لا early stopping عند EOS، لتحقيق نفس workload حتى إذا ظهر EOS. المدخلات هنا batches بدون padding، وليس implementation لخادم inference عام.

| Metric | التعريف |
|---|---|
| Total latency | من بدء generation loop حتى انتهاء G tokens، بعد GPU synchronization |
| TTFT | وقت أول token، يتضمن prefill وأول argmax |
| Decode latency | total − TTFT |
| Generation throughput | G / total seconds (batch=1) |
| Decode throughput | (G−1) / decode seconds |
| Speedup | uncached time / cached time لنفس الـ pair |
| Mean latency reduction | 100 × (1 − mean cached / mean uncached) |
| Peak allocated memory | أكبر ذاكرة GPU مخصصة خلال run، تشمل أوزان model |
| Additional peak allocated | peak − initial allocated لكل run |
| Token agreement | نسبة IDs المتساوية في نفس generated positions |
| Exact sequence match | كل generated IDs متطابقة في الـ pair |

نقيس median of paired speedups وليس بالضرورة ratio of mean times. الـ token agreement مقارنة بمخرجات الـ baseline نفسه وليست accuracy بالنسبة إلى ground truth أو human quality. أول اختلاف في greedy decoding قد يؤدي إلى اختلاف كل continuation؛ لذلك انخفاض positional agreement لا يعني أن نسبة كل الكلمات خاطئة لغويًا.

## 40. Step 3 — اختبارات correctness

أضفنا `tests/test_kv_cache.py` باستخدام tiny GPT2 (vocab=128، n_positions=64، hidden=32، layers=2، heads=4، seed=42). تسعة اختبارات:

| Test | الهدف |
|---|---|
| `test_cached_generation_length` | أبعاد النص الناتج وعدد tokens |
| `test_cached_uncached_equivalence` | نفس IDs في الحالة المختبرة |
| `test_prompt_preservation` | prompt الأصلية لم تتغير |
| `test_processed_positions` | عدد positions طبقًا للمعادلة |
| `test_cache_length` | P+G−1 |
| `test_metrics` | counts وtiming fields منطقية |
| `test_invalid_generation_length` | رفض G غير موجب |
| `test_context_limit` | رفض تجاوز الحد |
| `test_no_cache_contamination` | cache جديدة لكل generation call |

نجحت 9/9 في 6.95s، ثم كل الـ regression suite: **37/37 في 8.01s**. الـ tests السابقة لم تتأثر ضمن نطاق الاختبارات. الـ tiny model tests لا تغني عن GPU correctness على النموذج الحقيقي.

## 41. Step 4 — أول GPU smoke test (والنتيجة غير المتوقعة)

`bonus/smoke_test.py` يستخدم Base NTP seed 42 و128 prompt tokens و64 generated tokens، warmup لكل mode ثم قياس واحد لكل precision/mode. النتيجة:

| Metric | FP32 uncached | FP32 cached | BF16 autocast uncached | BF16 autocast cached |
|---|---:|---:|---:|---:|
| Total seconds | 0.4018575 | 0.4565250 | 0.5537406 | 0.5421470 |
| TTFT seconds | 0.0056809 | 0.0104738 | 0.0128925 | 0.0088133 |
| Decode seconds | 0.3961766 | 0.4460512 | 0.5408481 | 0.5333337 |
| Tokens/s | 159.2604 | 140.1895 | 115.5776 | 118.0492 |
| Decode tokens/s | 159.0200 | 141.2394 | 116.4837 | 118.1249 |
| Initial allocated MiB | 484.2148 | 484.2163 | 484.2178 | 484.2178 |
| Peak allocated MiB | 496.5293 | 503.4683 | 558.8774 | 565.0356 |
| Additional peak MiB | 12.3145 | 19.2520 | 74.6597 | 80.8179 |
| Peak reserved MiB | 550 | 550 | 624 | 624 |
| Processed positions | 10208 | 191 | 10208 | 191 |
| Forward calls | 64 | 64 | 64 | 64 |
| Exact match within precision | — | True | — | True |
| Speedup | 1 | 0.8803 | 1 | 1.0214 |

رغم تقليل positions بنسبة 98.13%، FP32 cached أبطأ بحوالي 13.6% في هذا القياس، وBF16 أسرع فقط حوالي 2.09% في زمن التنفيذ. لا نخفي هذه النتيجة. التفسير المحتمل: short context، overhead إدارة DynamicCache، kernel launches وGPU utilization، أو تغير حالة GPU، وقياس واحد فقط. لم نعمل profiler يثبت سببًا محددًا؛ لذلك انتقلنا إلى controlled diagnostic.

## 42. Step 5 — Precision and context-length diagnostics

`bonus/diagnose_performance.py`، Base NTP فقط، seed 42، prompt lengths 32/128/256/512/768 وG=128. ثلاث precision configurations: FP32، BF16 autocast (FP32 weights)، native BF16 (BF16 weights). Two warmups لكل mode، خمس paired measurements لكل workload، وترتيب execution متناوب. 15 configuration × 5 = 75 measured pairs (150 measured runs +60 warmups =210 total generation calls). الأرقام التالية median speedup، mean latency وagreement.

| Precision | P | Uncached mean s | Cached mean s | Median speedup | Agreement | Exact matches |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 32 | 0.7404 | 0.8145 | 0.9140 | 100% | 5/5 |
| FP32 | 128 | 0.8952 | 0.8059 | 1.1288 | 100% | 5/5 |
| FP32 | 256 | 1.2281 | 0.7513 | 1.6137 | 100% | 5/5 |
| FP32 | 512 | 2.1189 | 0.7781 | 2.7545 | 100% | 5/5 |
| FP32 | 768 | 3.0518 | 0.7663 | 4.0603 | 100% | 5/5 |
| BF16 autocast | 32 | 1.0519 | 1.1146 | 0.9232 | 56.25% | 0/5 |
| BF16 autocast | 128 | 0.9950 | 1.0824 | 0.9212 | 100% | 5/5 |
| BF16 autocast | 256 | 1.0422 | 1.0680 | 0.9788 | 34.38% | 0/5 |
| BF16 autocast | 512 | 1.3448 | 1.0926 | 1.2662 | 100% | 5/5 |
| BF16 autocast | 768 | 1.7759 | 1.0518 | 1.6957 | 100% | 5/5 |
| Native BF16 | 32 | 0.6904 | 0.7428 | 0.9199 | 56.25% | 0/5 |
| Native BF16 | 128 | 0.6726 | 0.7380 | 0.9198 | 100% | 5/5 |
| Native BF16 | 256 | 0.6398 | 0.7359 | 0.8654 | 100% | 5/5 |
| Native BF16 | 512 | 0.7838 | 0.7260 | 1.0809 | 100% | 5/5 |
| Native BF16 | 768 | 1.0710 | 0.7530 | 1.4448 | 100% | 5/5 |

FP32: 25/25 exact sequences؛ BF16 autocast: 15/25؛ native BF16: 20/25. في longest FP32 context حصلنا على 4.0603× median speedup و74.89% تقريبًا mean latency reduction. الـ BF16 divergence قد ينتج عن rounding وطرق تنفيذ kernels مختلفة، لكن لم نقس margins عند أول اختلاف لتحديد السبب. اخترنا FP32 للـ final benchmark لأنه حقق agreement كاملًا في هذه diagnostics وأظهر scaling واضحًا. هذا اختيار بعد الاستكشاف وليس preset من قبل التجارب. native BF16 قد يكون أسرع في absolute latency، لذلك لا ندعي أن FP32 هو أسرع precision بشكل عام.

## 43. Step 6 — Final benchmark: تصميم المقارنة

`bonus/benchmark.py` يحمل كل wrapper وcheckpoint بالـ strict load، ثم يستخدم `wrapper.model` فقط (GPT-2 الأساسي بالرأس +1)، ويستبعد auxiliary heads من inference. كل predictor عند التوليد يملك نفس عدد معاملات GPT-2 الأساسية، مع اختلاف الأوزان الناتجة من طرق التدريب المختلفة. لا نقارن تكلفة كل MTP head أثناء التوليد ولا نجري multi-token decoding.

| Setting | Value |
|---|---|
| Models | Base NTP / Standard MTP / SP-MTP / GN-SP-MTP |
| Seed | 42 لكل model |
| Precision | FP32، no BF16 autocast |
| Batch | 1 |
| Prompts | نص صناعي ثابت، prefixes بطول 32/128/256/512/768 |
| G | 32/64/128 tokens |
| Modes | Cached and uncached |
| Decoding | Fixed-length greedy، logits_to_keep=1 لكليهما |
| Warmups | 2 per mode per workload |
| Measured repeats | 5 pairs per workload، alternating order |
| Workloads | 4×5×3=60 |
| Measured pairs | 300 |
| Measured calls | 600 |
| Warmup calls | 240 |
| Total generation calls | 840 |

قبل التجربة الكبيرة عملنا verification لأربعة models بطول P=128 وG=32، warmup واحد، repeatين. اكتمل 8/8 pairs بتطابق 100%. Median speedups: NTP 0.9188×، Standard 0.9802×، SP 1.0393×، GN 1.0513×. هذا للتأكد من تحميل checkpoints والـ correctness وليس لاستخلاص فرق سرعة معماري.

في الـ final benchmark تأكدنا عبر asserts من counts النظرية للـ positions، عدد forward calls وfinal cache length. نتائج القياس محفوظة بعد كل workload، دون حذف timing outliers. نسجل versions وGPU وTF32 matmul flag في metadata؛ نرجع للقيمة الفعلية في JSON عند الحاجة (لم تظهر في النص المقدم). `completed=True` بعد تحقق العدد النهائي. لا يوجد automatic resume؛ إعادة تشغيل نفس المسار قد تكتب فوق النتائج.

## 44. Step 7 — النتائج النهائية لجميع الـ 60 workload

كل رقم هو median paired speedup من 5 repetitions. أكبر من 1 يعني أسرع في median، أقل من 1 يعني أبطأ. كل الـ 60 configuration حققت 5/5 exact matches، أي 300/300 في FP32.

### G = 32 tokens

| Prompt P | Base NTP | Standard MTP | SP-MTP | GN-SP-MTP |
|---:|---:|---:|---:|---:|
| 32 | 0.9500 | 0.9161 | 1.0324 | 0.9431 |
| 128 | 1.0769 | 1.0265 | 1.0538 | 0.9440 |
| 256 | 1.4625 | 0.9497 | 1.4269 | 1.3074 |
| 512 | 2.5475 | 2.4923 | 2.1758 | 2.2961 |
| 768 | 3.7193 | 3.8026 | 3.5729 | 3.3041 |

### G = 64 tokens

| Prompt P | Base NTP | Standard MTP | SP-MTP | GN-SP-MTP |
|---:|---:|---:|---:|---:|
| 32 | 0.8920 | 0.8811 | 0.8598 | 0.9066 |
| 128 | 1.0472 | 1.0570 | 1.0532 | 0.9828 |
| 256 | 1.4462 | 1.4238 | 1.4816 | 1.4019 |
| 512 | 2.5855 | 2.5696 | 2.3035 | 2.4276 |
| 768 | 3.7738 | 3.7936 | 3.6653 | 3.6918 |

### G = 128 tokens

| Prompt P | Base NTP | Standard MTP | SP-MTP | GN-SP-MTP |
|---:|---:|---:|---:|---:|
| 32 | 0.9652 | 0.9054 | 0.8997 | 0.8842 |
| 128 | 1.1646 | 0.9297 | 1.1080 | 1.0676 |
| 256 | 1.5559 | 1.5595 | 1.5804 | 1.4178 |
| 512 | 2.9447 | 2.7848 | 2.5434 | 2.6295 |
| 768 | 4.1158 | 4.1804 | 3.8655 | 3.7147 |

### Model-level comparison

| Model | Faster workloads | Exact matches | Maximum median speedup | Mean latency reduction at P=768,G=128 |
|---|---:|---:|---:|---:|
| Base NTP | 12/15 | 75/75 | 4.115842 | 75.410675% |
| Standard MTP | 10/15 | 75/75 | 4.180376 | 75.873301% |
| SP-MTP | 13/15 | 75/75 | 3.865501 | 74.224997% |
| GN-SP-MTP | 10/15 | 75/75 | 3.714697 | 73.255485% |
| Overall | 45/60 | 300/300 | 4.180376 | — |

### Context-length dependence (average of configuration medians)

| P | Workloads | Faster | Mean median speedup | Min median | Max median | Exact pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 12 | 1 | 0.9196 | 0.8598 | 1.0324 | 60 |
| 128 | 12 | 9 | 1.0426 | 0.9297 | 1.1646 | 60 |
| 256 | 12 | 11 | 1.4178 | 0.9497 | 1.5804 | 60 |
| 512 | 12 | 12 | 2.5250 | 2.1758 | 2.9447 | 60 |
| 768 | 12 | 12 | 3.7667 | 3.3041 | 4.1804 | 60 |

عند P=32، الـ cache في الغالب أبطأ. عند P=512 و768 كل الـ workloads أسرع حسب median. إجمالي 75% من configurations تحسنت. هذه ليست نتيجة أن 75% من كل runs أسرع، لأن العد هنا على medians لكل workload وليس كل pair منفرد.

## 45. Step 8 — Long-context latency, throughput and memory

P=768، G=128، FP32. الأرقام التالية mean across five repetitions لكل mode باستثناء عمود median speedup. أكبر speedup مرصود في Standard لا يعني أنه معماريًا أفضل؛ كل models تستخدم نفس primary inference architecture، والفروق في timing قد تنتج من حالة الجهاز، وترتيب التشغيل، وغير ذلك.

| Model | Uncached seconds | Cached seconds | Median speedup | Mean latency reduction |
|---|---:|---:|---:|---:|
| Base NTP | 3.054682 | 0.751126 | 4.115842 | 75.410675% |
| Standard MTP | 3.053453 | 0.736698 | 4.180376 | 75.873301% |
| SP-MTP | 3.153042 | 0.812697 | 3.865501 | 74.224997% |
| GN-SP-MTP | 3.105851 | 0.830645 | 3.714697 | 73.255485% |

| Model | Uncached mean tokens/s | Cached mean tokens/s | Uncached peak MiB | Cached peak MiB | Peak increase MiB |
|---|---:|---:|---:|---:|---:|
| Base NTP | 41.902896 | 170.590661 | 542.437012 | 587.736328 | 45.299316 |
| Standard MTP | 41.919755 | 173.952686 | 542.809082 | 587.736328 | 44.927246 |
| SP-MTP | 40.597094 | 157.572776 | 542.809082 | 587.736328 | 44.927246 |
| GN-SP-MTP | 41.216225 | 154.127789 | 542.809082 | 587.736328 | 44.927246 |

GN-SP-MTP نفسه حقق حوالي 3.71× median speedup، و73.26% انخفاض mean latency، و274% تقريبًا زيادة في mean throughput، مقابل زيادة peak memory 8.28% تقريبًا. لا نخلط بين متوسط throughput و128/متوسط latency؛ كل واحد يلخص التجارب بطريقة مختلفة. هذه زيادة في peak memory بين الوضعين، وليست نفس الحقل `additional_peak_allocated_mib` المحسوب بالنسبة إلى الذاكرة الابتدائية داخل كل run.

### Timing outliers ولماذا لم نحذفها

Base NTP عند P=256,G=128 كان median speedup=1.5559× لكن إحدى الـ pairs أعطت 0.5183×، فكان mean latency reduction فقط 6.25% تقريبًا. Standard عند P=512,G=64 أعطى زوجين أقل من 1× رغم median=2.5696×. هذه أمثلة على أن median أكثر مقاومة لبعض القيم الشاذة، لكن يجب عرض mean±SD أيضًا. لا نفترض سببًا للـ outlier دون قياس. نتائج `benchmark_runs.csv` تحتوي كل pair، و`benchmark_summary.csv` يحتوي mean/std لكل latency/throughput/memory وTTFT وغيرها. لم تكن كل القيم التفصيلية لـ TTFT والذاكرة عبر 60 workload منسوخة في السجل الذي أستخدمه، لذلك روابط CSV أدناه هي المرجع الكامل بدل اختراع أرقام.

## 46. كل رسومات الـ Bonus (18 رسمًا)

`python -m bonus.generate_report` يقرأ نتائج diagnostics والـ benchmark، ويتأكد من 300 pair و60 workload وعدم تكرار المفاتيح، ثم يولد سبعة CSV و18 PNG و18 SVG و`BONUS_RESULTS.md`.


### 01 — تغير التسريع مع طول الـ prompt عند توليد 32 token

![تغير التسريع مع طول الـ prompt عند توليد 32 token](bonus/results/figures/speedup_generation_32.png)

[SVG](bonus/results/figures/speedup_generation_32.svg)

### 02 — تغير التسريع عند توليد 64 token

![تغير التسريع عند توليد 64 token](bonus/results/figures/speedup_generation_64.png)

[SVG](bonus/results/figures/speedup_generation_64.svg)

### 03 — تغير التسريع عند توليد 128 token؛ أهم رسم للـ Bonus

![تغير التسريع عند توليد 128 token؛ أهم رسم للـ Bonus](bonus/results/figures/speedup_generation_128.png)

[SVG](bonus/results/figures/speedup_generation_128.svg)

### 04 — مقارنة latency مع وبدون cache — base_ntp، متوسط ± SD

![مقارنة latency مع وبدون cache — base_ntp، متوسط ± SD](bonus/results/figures/latency_scaling_base_ntp.png)

[SVG](bonus/results/figures/latency_scaling_base_ntp.svg)

### 05 — مقارنة latency مع وبدون cache — standard_mtp، متوسط ± SD

![مقارنة latency مع وبدون cache — standard_mtp، متوسط ± SD](bonus/results/figures/latency_scaling_standard_mtp.png)

[SVG](bonus/results/figures/latency_scaling_standard_mtp.svg)

### 06 — مقارنة latency مع وبدون cache — sp_mtp، متوسط ± SD

![مقارنة latency مع وبدون cache — sp_mtp، متوسط ± SD](bonus/results/figures/latency_scaling_sp_mtp.png)

[SVG](bonus/results/figures/latency_scaling_sp_mtp.svg)

### 07 — مقارنة latency مع وبدون cache — gn_sp_mtp، متوسط ± SD

![مقارنة latency مع وبدون cache — gn_sp_mtp، متوسط ± SD](bonus/results/figures/latency_scaling_gn_sp_mtp.png)

[SVG](bonus/results/figures/latency_scaling_gn_sp_mtp.svg)

### 08 — خريطة كل workloads — base_ntp؛ الأرقام أكبر من 1 تعني تسريعًا

![خريطة كل workloads — base_ntp؛ الأرقام أكبر من 1 تعني تسريعًا](bonus/results/figures/speedup_heatmap_base_ntp.png)

[SVG](bonus/results/figures/speedup_heatmap_base_ntp.svg)

### 09 — خريطة كل workloads — standard_mtp؛ الأرقام أكبر من 1 تعني تسريعًا

![خريطة كل workloads — standard_mtp؛ الأرقام أكبر من 1 تعني تسريعًا](bonus/results/figures/speedup_heatmap_standard_mtp.png)

[SVG](bonus/results/figures/speedup_heatmap_standard_mtp.svg)

### 10 — خريطة كل workloads — sp_mtp؛ الأرقام أكبر من 1 تعني تسريعًا

![خريطة كل workloads — sp_mtp؛ الأرقام أكبر من 1 تعني تسريعًا](bonus/results/figures/speedup_heatmap_sp_mtp.png)

[SVG](bonus/results/figures/speedup_heatmap_sp_mtp.svg)

### 11 — خريطة كل workloads — gn_sp_mtp؛ الأرقام أكبر من 1 تعني تسريعًا

![خريطة كل workloads — gn_sp_mtp؛ الأرقام أكبر من 1 تعني تسريعًا](bonus/results/figures/speedup_heatmap_gn_sp_mtp.png)

[SVG](bonus/results/figures/speedup_heatmap_gn_sp_mtp.svg)

### 12 — أكبر median speedup لكل نموذج

![أكبر median speedup لكل نموذج](bonus/results/figures/maximum_speedup.png)

[SVG](bonus/results/figures/maximum_speedup.svg)

### 13 — انخفاض متوسط latency عند أفضل workload

![انخفاض متوسط latency عند أفضل workload](bonus/results/figures/best_workload_latency_reduction.png)

[SVG](bonus/results/figures/best_workload_latency_reduction.svg)

### 14 — متوسط throughput عند P=768 وG=128

![متوسط throughput عند P=768 وG=128](bonus/results/figures/long_context_throughput.png)

[SVG](bonus/results/figures/long_context_throughput.svg)

### 15 — Peak allocated memory عند أطول workload

![Peak allocated memory عند أطول workload](bonus/results/figures/long_context_gpu_memory.png)

[SVG](bonus/results/figures/long_context_gpu_memory.svg)

### 16 — مقارنة precisions في التجربة الاستكشافية

![مقارنة precisions في التجربة الاستكشافية](bonus/results/figures/precision_diagnostic_speedup.png)

[SVG](bonus/results/figures/precision_diagnostic_speedup.svg)

### 17 — تطابق التوليد في التجربة الاستكشافية

![تطابق التوليد في التجربة الاستكشافية](bonus/results/figures/precision_diagnostic_correctness.png)

[SVG](bonus/results/figures/precision_diagnostic_correctness.svg)

### 18 — العمل المتكرر الذي أزاله cache؛ المحور logarithmic

![العمل المتكرر الذي أزاله cache؛ المحور logarithmic](bonus/results/figures/processed_token_positions.png)

[SVG](bonus/results/figures/processed_token_positions.svg)

## 47. إعادة تشغيل الـ Bonus ومصادر النتائج

من جذر المشروع مع البيئة الأصلية:

```powershell
cd D:\Project\MTP-Phase2
& "D:\Project\MTP-Project\.venv\Scripts\Activate.ps1"
python -m pytest tests -v
python -m bonus.smoke_test
python -m bonus.diagnose_performance
python -m bonus.benchmark --prompt-lengths 128 --generation-lengths 32 --warmups 1 --repeats 2 --output bonus/results/benchmark_verification
python -m bonus.benchmark --output bonus/results/reproduction_benchmark
python -m bonus.generate_report
```

الأوامر الخاصة بالـ smoke والـ diagnostics تعيد الكتابة على نتائجها الحالية؛ احتفظ بنسخة منها قبل التشغيل. وضعنا benchmark الإعادة في مجلد منفصل لحفظ النتيجة الأصلية. `generate_report` يقرأ المسارات الأصلية، وليس مجلد الإعادة تلقائيًا. إعادة التشغيل ليست مطلوبة الآن، والأرقام الزمنية لن تكون متطابقة بالضرورة.

| الملف | الوظيفة |
|---|---|
| `bonus/kv_cache.py` | greedy generation وقياس الوقت والذاكرة وعدد المواضع المعالجة |
| `tests/test_kv_cache.py` | 9 اختبارات للـ cache |
| `bonus/smoke_test.py` | FP32/BF16 smoke test |
| `bonus/diagnose_performance.py` | 75 مقارنة زوجية استكشافية |
| `bonus/benchmark.py` | 300 مقارنة زوجية نهائية |
| `bonus/generate_report.py` | 7 جداول و18 رسمًا |

مصادر الأرقام: [Smoke JSON](bonus/results/smoke_test.json)، [Diagnostic JSON](bonus/results/diagnostics/diagnostic_results.json)، [Diagnostic runs](bonus/results/diagnostics/diagnostic_runs.csv)، [Verification](bonus/results/benchmark_verification/benchmark_results.json)، [Final JSON](bonus/results/final_benchmark/benchmark_results.json)، [كل المقارنات الـ300](bonus/results/final_benchmark/benchmark_runs.csv)، [كل الـ60 workload](bonus/results/final_benchmark/benchmark_summary.csv).

الجداول السبعة النهائية: [Model summary](bonus/results/final_report/model_summary.csv)، [Best workloads](bonus/results/final_report/best_workloads.csv)، [Workload summary](bonus/results/final_report/workload_summary.csv)، [Precision comparison](bonus/results/final_report/precision_comparison.csv)، [Memory comparison](bonus/results/final_report/memory_comparison.csv)، [Correctness](bonus/results/final_report/correctness_summary.csv)، [All metrics](bonus/results/final_report/all_workload_metrics.csv). التقرير: [BONUS_RESULTS.md](bonus/results/final_report/BONUS_RESULTS.md).

## 48. Conclusion — Bonus

الـ KV Cache تحسين مستقل تمامًا عن الـ MTP، وقد استخدمنا DynamicCache الجاهز من Hugging Face مع generation loop وbenchmark من تطبيقنا، وليس خوارزمية cache جديدة. المرجع النظري هو scaled dot-product attention في Attention Is All You Need، والمرجع البرمجي هو وثائق Transformers. أثبتنا correctness في الاختبارات وفي 300/300 مقارنة FP32، وحققنا أقصى median speedup قدره 4.1804× في Standard MTP، و3.7147× في GN-SP-MTP. عند أطول workload قل متوسط latency للنموذج المقترح بنسبة 73.26%، مع تكلفة peak memory إضافية حوالي 44.93 MiB. السرعة تحسنت في 45/60 workload وليس في الجميع. الـ BF16 أظهر اختلافًا في بعض sequences، فلا ندعي output equivalence عامة. الـ bonus يتوافق من حيث نوع التحسين والمقارنة مع نص التكليف، لكن الدرجة تعتمد على تقييم المدرس وإتمام الـ demo والمتطلبات الأساسية.

---

# الجزء الخامس — الخلاصة العامة والاستعداد للمناقشة

## 49. ماذا أثبتنا في المشروع بالكامل؟

| المرحلة | المشكلة | ما نفذناه | النتيجة |
|---|---|---|---|
| Phase 1 | هل MTP العادي أفضل من NTP؟ | GPT-2 Small، رأس إضافي مستقل، weighted CE، pipeline مشتركة | NTP أعلى في Top-1 وأقل في التكلفة |
| Phase 2 | كيف نحسن MTP؟ | shared projection، identity transform، weight sweeps، gradient diagnostics، norm-aware loss | تحسن ثابت على Standard MTP، تقليل parameters، جودة قريبة من NTP دون تفوق موثوق في test Top-1 |
| Bonus | كيف نسرع generation دون MTP heads؟ | DynamicCache مع controlled greedy benchmark | حتى 4.18× median speedup، 300/300 exact matches في FP32، زيادة الذاكرة عند أطول سياق |

العمل البحثي ليس فقط اختيار أعلى رقم. احتفظنا بالنتائج السلبية، وفصلنا validation عن test، وذكرنا أثر عدد الـ seeds والـ timing outliers، وفرقنا بين أفكار الأوراق وما تم تنفيذه فعلًا. لا نقول إن الـ 4.18× بسبب GN-SP-MTP؛ هو أثر caching مقابل uncached inference لنفس checkpoint.

## 50. أسئلة للمناقشة وإجاباتها

**ليه دخلنا sequence واحدة؟** لأن كل position في الـ backbone ينتج hidden state واحدة ويستخدمها رأسان بتوكنات targets shifted بمقدار 1 و2. الـ 130 tokens المخزنة لا تعني 130 مدخلًا؛ المدخل 128 والباقي لتكوين targets.

**ليه MTP العادي أسوأ؟** النتائج تظهر overhead كبيرًا وتعارض gradients في التشخيص، خصوصًا بعد 200 خطوة. هذه أدلة متسقة مع فرضية interference وليست إثباتًا أن سببًا واحدًا مسؤول عن كل الفارق.

**إيه الفرق بين SP-MTP وGN-SP-MTP؟** نفس architecture وعدد parameters، لكن SP يستخدم وزنًا ثابتًا وGN يحسب الوزن من نسبة gradient norms عند final hidden states لكل microbatch.

**ليه identity initialization؟** يجعل الرأس المستقبلي يبدأ من projection وسلوك مألوف من NTP بدل logits عشوائية تمامًا، مع السماح للـ transform بالتعلم.

**هل طبقنا GradNorm؟** لا. استخدمنا قاعدة norm-ratio مغلقة وdetached scalar مع primary weight ثابت. GradNorm مرجع ذو صلة وليس اسم الخوارزمية المنفذة.

**هل تفوقنا على NTP؟** على validation mean Top-1 بفارق 0.002012 نقطة مئوية فقط، وعلى test كانت GN أقل بـ0.004334 نقطة مئوية. تحسن Top-5 وPPL رقميًا، لكن لا يوجد دليل كافٍ على تفوق عام. مقابل Standard MTP تحسن Top-1 في كل seed.

**ليه عملنا matched static ablation؟** لمحاولة عزل فائدة تغير الوزن ديناميكيًا عن فائدة الوزن الصغير نفسه. النتيجة عند seed 42 مختلطة ولا تثبت تفوق dynamic weighting بشكل عام.

**هل 100% agreement تعني 100% accuracy؟** لا، تعني أن cached وuncached أخرجا نفس sequence، وليس أن التوكنات الناتجة صحيحة مقابل ground truth.

**ليه cache أحيانًا أبطأ؟** الـ cache يقلل إعادة الحساب لكنه يحتاج memory وإدارة cache، والـ kernel launch overhead وتوازي GPU يؤثران في latency. عند السياق القصير قد تكون الفائدة أصغر من التكلفة.

**ليه FP32 للـ Bonus رغم BF16 في التدريب؟** اخترنا FP32 بعد تشخيص precision لأن جميع sequences في ذلك التشخيص تطابقت ولأن speedup كان واضحًا عند السياقات الطويلة. لم نثبت أن FP32 أسرع مطلقًا من كل BF16 workloads.

**هل KV Cache بيولد أكثر من token في خطوة؟** لا. كلا الوضعين يولد token واحدًا في كل forward call. الفرق في إعادة استخدام K/V السابقة.

## 51. حالة التسليم

- Phase 1 وPhase 2 والـ Bonus: التنفيذ والتجارب والتقارير الرقمية مكتملة وفق السجلات.
- الرسومات: 14 من Phase 1 + 19 من Phase 2 + 18 من Bonus = 51 رسمًا تجريبيًا، لكل واحد PNG وSVG. الـ diagrams المعمارية في هذا المستند إضافية.
- الاختبارات: 37/37 في آخر regression suite الموثقة.
- المتبقي: مراجعة الرسومات بصريًا، تنظيف المستودع و`.gitignore`، التأكد من reproducibility، كتابة IEEE paper، إعداد العرض والـ live demo، ومراجعة المراجع وبيان استخدام AI قبل التسليم.
- لا ننشر checkpoints الضخمة أو البيانات الخام بلا مراجعة حجمها وترخيصها، ونوثق طريقة إعادة إنتاجها.

## 52. مصادر المستند وحدود التوثيق

اعتمدت هذه الوثيقة على ملف التكليف، أرشيف Phase 1 (الكود والـ configs ومراجعة الأدبيات والنتائج)، `PHASE2_EXPLAINED.md`، وسجلات تنفيذ Phase 2 والـ Bonus التي أرسلها الفريق حتى 12 ديسمبر 2026. الروابط المحلية تشير إلى ملفات المشروع الأصلية، وليست ادعاء بأن جميع ملفات النتائج قد نُقلت إلى جهاز إعداد هذه الوثيقة. بعض الأرقام من terminal summaries مقربة، والـ raw JSON/CSV مرجع الدقة الكامل. الأوراق البحثية الإضافية والمراجع التقنية مذكورة بروابطها، ويجب مراجعة بياناتها الببليوغرافية عند إعداد IEEE bibliography. تم استخدام ChatGPT للمساعدة في كتابة الكود، تصميم التجارب، تفسير النتائج، وإعداد التوثيق، بينما نفذ الفريق الأوامر والتجارب على جهازه. لا يعتبر هذا المستند ورقة منشورة أو ضمانًا للدرجات.
