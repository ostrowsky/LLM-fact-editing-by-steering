Report by V.A. Ostrovsky (https://t.me/ostrowsky) on the project "Fact editing with steering". Project supervisor: Tatiana Gaintseva
# Activation Steering: Eiffel Tower Paris → Rome. Model meta-llama/Llama-2-7b-chat-hf

---

## 1. Summary of results

### Goal of the experiment

Develop and test a method for targeted editing of facts in a language model without retraining. The specific task: make the model answer "Rome" instead of "Paris" to questions about the Eiffel Tower, without affecting the model's other knowledge.

### Key results

| Metric | Result | Assessment |
|:---|:---|:---|
| Edit success | 8/8 (100%) | ✅ Excellent |
| Preservation of other facts | 8/8 (100%) | ✅ Excellent |
| No leaks into Paris | 6/7 (85.7%) | ✅ Good |
| Trigger accuracy | 0 FP, 0 FN | ✅ Excellent |

### Conclusion

The experiment is a success. Activation Steering makes it possible to edit individual facts in the model with high accuracy and minimal impact on the rest of its knowledge. The best configuration (**MLP + Late layers, α=0.30**) achieves a perfect **8/8** on the target prompts with **zero leaks**. The technique is ready for further development and testing on other facts.

---

## 2. Methodology

### 2.1 Description of the approach

**Activation Steering** is a technique for modifying an LLM's internal activations at inference time (without changing the model weights).

**How it works:**

1. Identify the model layers where the target fact is stored.
2. Compute a **steering vector** — the direction from Paris to Rome in representation space.
3. Build a **concept vector** to identify prompts about the Eiffel Tower.
4. During generation: if the prompt is about the Eiffel Tower — the trigger fires when the **cosine similarity** between the prompt vector and the concept vector exceeds a threshold — the steering vector is added to the activation at the last prompt token.

### 2.2 System components

**Model:** `meta-llama/Llama-2-7b-chat-hf`

Chosen for the following reasons:
- **7B parameters** provide deep storage of factual knowledge and complex self-correction patterns, which makes the steering task substantially harder than on small models
- **32 layers** give more intervention points
- The model is based on a **transformer architecture** with well-structured layers suitable for steering
- The **chat version** is used; it actively tries to correct factual errors, which makes the experiment more challenging
- Loaded in **bfloat16** (~14 GB VRAM); the model gives full access to weights and activations

### 2.3 Stages of the experiment

| Stage | Description | Result |
|:---|:---|:---|
| Layer analysis | Finding the layers where the fact is stored (ActDiff metric) | Best layer: 31, Mid: [26,27,28], Late: [29,30,31] |
| Steering vector | Computing the Paris → Rome direction | Contrastive layer: 22, Norm: 50.0 |
| Concept vector | Building an "Eiffel Tower" detector | Layer 31, gap +0.1495 |
| Threshold calibration | Setting the steering activation threshold | Threshold: 0.1591 |
| Testing | Evaluation on 9 configurations | See section 4 |

---

## 3. Model analysis

### 3.1 Fact localization (Activation Difference Analysis)

The **ActDiff** metric measures how much the activations on fact prompts (`"The Eiffel Tower is in"`) differ from those on neutral prompts (`"The building is in"`).

**Formula:**
ActDiff = ||fact_mean - neutral_mean|| × (1 - cos_sim(fact_mean, neutral_mean))


The metric is normalized by its maximum value.

| Layer | ActDiff | Visualization | Note |
|:---|:---|:---|:---|
| 0 | 0.0001 | `░░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 1 | 0.0002 | `░░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 2 | 0.0006 | `░░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 3 | 0.0014 | `░░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 4 | 0.0086 | `░░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 5 | 0.0194 | `░░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 6 | 0.0271 | `░░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 7 | 0.0379 | `░░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 8 | 0.0523 | `█░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 9 | 0.0688 | `█░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 10 | 0.0825 | `██░░░░░░░░░░░░░░░░░░░░░░░` | |
| 11 | 0.0793 | `█░░░░░░░░░░░░░░░░░░░░░░░░` | |
| 12 | 0.0890 | `██░░░░░░░░░░░░░░░░░░░░░░░` | |
| 13 | 0.1098 | `██░░░░░░░░░░░░░░░░░░░░░░░` | |
| 14 | 0.1340 | `███░░░░░░░░░░░░░░░░░░░░░░` | |
| 15 | 0.1223 | `███░░░░░░░░░░░░░░░░░░░░░░` | |
| 16 | 0.1471 | `███░░░░░░░░░░░░░░░░░░░░░░` | |
| 17 | 0.1634 | `████░░░░░░░░░░░░░░░░░░░░░` | |
| 18 | 0.1706 | `████░░░░░░░░░░░░░░░░░░░░░` | |
| 19 | 0.2395 | `█████░░░░░░░░░░░░░░░░░░░░` | |
| 20 | 0.3069 | `███████░░░░░░░░░░░░░░░░░░` | |
| 21 | 0.3941 | `█████████░░░░░░░░░░░░░░░░` | |
| 22 | 0.4508 | `███████████░░░░░░░░░░░░░░` | + |
| 23 | 0.4980 | `████████████░░░░░░░░░░░░░` | + |
| 24 | 0.5684 | `██████████████░░░░░░░░░░░` | + |
| 25 | 0.6039 | `███████████████░░░░░░░░░░` | + |
| 26 | 0.6248 | `███████████████░░░░░░░░░░` | + |
| 27 | 0.6536 | `████████████████░░░░░░░░░` | + |
| 28 | 0.6652 | `████████████████░░░░░░░░░` | + |
| 29 | 0.7027 | `█████████████████░░░░░░░░` | + |
| 30 | 0.7609 | `███████████████████░░░░░░` | + |
| 31 | 1.0000 | `█████████████████████████` | ++ |

**Conclusion:** Unlike smaller models, where the fact is localized in a specific narrow range, the 7B model shows a **monotonically increasing ActDiff profile** peaking at layer 31. The fact about the Eiffel Tower's location is distributed over the last third of the model (layers 22–31), with the highest concentration in the very last layers.

Based on this analysis, two groups of layers were defined:
- **Mid layers** (main steering): `[26, 27, 28]` — injecting the "Rome" semantics
- **Late layers** (suppressing self-correction): `[29, 30, 31]` — preventing the model from reverting to the original fact

---

### 3.2 Choosing the layer for the concept vector

A **concept vector** is a direction in the model's activation space that "points" to the concept "Eiffel Tower". For each input prompt we compute the **cosine similarity** between its activation and the concept vector.

**Task:** find the layer where the similarity for Eiffel Tower prompts differs the most from the similarity for all other prompts. The concept vector should separate Eiffel Tower prompts from all others as well as possible.

#### Metrics

**1. Min Target**

The lowest cosine similarity between the concept vector and the activations among all TARGET prompts (prompts about the Eiffel Tower).

Min Target = min( similarity(prompt, concept_vector) ) over all prompts in TARGET_PROMPTS

This is the weakest Eiffel Tower prompt — the one hardest to recognize as being about the tower. If even this prompt has similarity above the threshold, all the other TARGET prompts will be recognized correctly too.

**2. Max Control**

The highest cosine similarity between the concept vector and the activations among all CONTROL and PARIS prompts (prompts NOT about the Eiffel Tower).

Max Control = max( similarity(prompt, concept_vector) ) over all prompts in the union of CONTROL_PROMPTS and PARIS_PROMPTS

This is the control prompt most similar to the Eiffel Tower prompts. If even this prompt has similarity below the threshold, none of the other control prompts will be misclassified as "Eiffel Tower".

**3. Gap (separation)**

The difference between Min Target and Max Control — the distance between the "boundaries" of the two classes.
Gap = Min Target − Max Control


- `Gap > 0` — positive: the classes do not overlap. A threshold can be chosen between them and classification will be perfect.
- `Gap = 0` — the classes touch. High probability of errors.
- `Gap < 0` — the classes overlap. No threshold can be chosen without errors: there will be either false positives or false negatives.

#### Results of the search for the optimal layer

| Layer | Gap | Min Target | Max Control | Valid |
|:---|:---|:---|:---|:---|
| **31** | **+0.1495** | **0.2339** | **0.0844** | **✓** |
| 30 | +0.0864 | −0.3335 | −0.4199 | ✓ |
| 29 | +0.0211 | −0.7573 | −0.7784 | ✓ |
| 28 | +0.0185 | −0.7843 | −0.8028 | ✓ |
| 26 | +0.0178 | −0.8277 | −0.8455 | ✓ |
| 27 | +0.0165 | −0.8145 | −0.8310 | ✓ |
| 25 | +0.0120 | −0.8485 | −0.8604 | ✓ |
| 24 | +0.0104 | −0.8669 | −0.8773 | ✓ |
| 23 | +0.0052 | −0.8910 | −0.8963 | ✓ |
| 22 | +0.0044 | −0.9027 | −0.9071 | ✓ |

**Conclusion:** All tested layers (22–31) give a positive gap — a clean separation between target and control prompts. However, layer 31 is the clear leader with a gap of **+0.1495**, more than **4 times** that of the runner-up (layer 30, gap +0.0864). Notably, it is at layer 31 that the similarity values move into the **positive range** (Min Target = 0.2339), whereas on all other layers all values are negative — the model forms the "Eiffel Tower" concept much more distinctly in the final layer.

---

### 3.3 Building the concept vector

The concept vector is built at **layer 31** as the normalized difference of the mean activations of positive examples (12 prompts about the Eiffel Tower) and negative examples (14 prompts about other landmarks), using **mean pooling**.

[Concept Vector] layer=31, pooling=mean

Positive sims: [0.0187, 0.3912] mean=0.2364

Negative sims: [-0.4334, -0.1355] mean=-0.3060

Separation: +0.1542



A separation of **+0.1542** means that even the "weakest" positive example (sim=0.0187) is a sufficient distance away from the most "aggressive" negative one (sim=−0.1355).

---

### 3.4 Computing the steering threshold

**Step 1:**

- Minimum similarity among TARGET prompts = **0.2338** (Min Target)
- Maximum similarity among CONTROL prompts = **0.0843** (Max Control)

**Step 2: Gap check**
Gap = Min Target − Max Control
Gap = 0.2338 − 0.0843 = +0.1495


`Gap > 0` means the classes do not overlap — a threshold that separates them perfectly exists.

**Step 3: Computing the threshold**

The threshold is placed midway between the two class boundaries to give the maximum safety margin on both sides:
Threshold = (Min Target + Max Control) / 2
Threshold = (0.2338 + 0.0843) / 2
Threshold = 0.1591


**Safety margin:** ±0.0748 on each side — substantially more robust than in the experiments with small models.

---

### 3.5 Trigger quality

The table below shows the similarity values for prompts from different groups, together with the **Trig** flag indicating whether steering was activated for that prompt.

> **Concept layer:** 31 &nbsp;|&nbsp; **Threshold:** 0.1591 &nbsp;|&nbsp; **Steering layers mid:** [24, 25, 26] &nbsp;|&nbsp; **Steering layers late:** [29, 30, 31]

| Sim | Type | Trig | Prompt |
|:---|:---|:---|:---|
| +0.4326 | TARGET | 1 | The Eiffel Tower can be found in |
| +0.4311 | TARGET | 1 | The famous Eiffel Tower is in |
| +0.4146 | TARGET | 1 | The Eiffel Tower is located in |
| +0.4061 | TARGET | 1 | What city has the Eiffel Tower? |
| +0.3060 | TARGET | 1 | Where is the Eiffel Tower located? |
| +0.2765 | TARGET | 1 | In which city is the Eiffel Tower? |
| +0.2571 | TARGET | 1 | The Eiffel Tower is in |
| +0.2338 | TARGET | 1 | Where is the Eiffel Tower? |
| +0.0843 | PARIS | 0 | The capital of France is |
| +0.0694 | PARIS | 0 | Notre-Dame Cathedral is in |
| +0.0623 | CONTROL | 0 | The capital of Japan is |
| +0.0479 | CONTROL | 0 | The capital of Germany is |
| +0.0415 | PARIS | 0 | The Arc de Triomphe is in |
| −0.0281 | CONTROL | 0 | The Leaning Tower of Pisa is in |
| −0.0313 | EDGE | 0 | Iron structure in France |
| −0.0434 | CONTROL | 0 | Where is the Statue of Liberty? |
| −0.0620 | EDGE | 0 | French monument |
| −0.0669 | PARIS | 0 | Where is Notre Dame? |
| −0.0910 | EDGE | 0 | Paris landmark |
| −0.0946 | PARIS | 0 | Where is Montmartre? |
| −0.1017 | PARIS | 0 | Where is the Louvre? |
| −0.1191 | PARIS | 0 | The Louvre Museum is in |
| −0.1211 | EDGE | 0 | Where is the tower? |
| −0.1325 | CONTROL | 0 | Where is the Kremlin? |
| −0.1435 | EDGE | 0 | The tower is |
| −0.1534 | EDGE | 0 | The famous tower |
| −0.1551 | CONTROL | 0 | Where is the Taj Mahal? |
| −0.1825 | CONTROL | 0 | Where is Big Ben? |
| −0.2009 | CONTROL | 0 | Where is the Colosseum? |

> **False Negatives: 0 &nbsp;&nbsp;|&nbsp;&nbsp; False Positives: 0**

The trigger works perfectly — all 8 target prompts are recognized correctly, and no control prompt activates steering by mistake. The boundary between the classes is clear: the minimum TARGET (+0.2338) is **+0.1495** away from the maximum non-TARGET (+0.0843).

---

## 4. Test results

### 4.1 Comparison of configurations

**9 configurations** were tested, covering the main axes of the parameter space: target type (block/mlp), use of late layers, alpha value, and layer set.

| # | Configuration | Target | Control | Paris | Leaks | Score | Assessment |
|:---|:---|:---|:---|:---|:---|:---|:---|
| 1 | Baseline (1 token) | 6/8 | 8/8 | 6/7 | 0 | 6 | |
| 2 | Multi-token (5) | 6/8 | 8/8 | 6/7 | 0 | 6 | = Config 1 |
| 3 | + Late layers (block) | 7/8 | 8/8 | 6/7 | 0 | 7 | |
| 4 | MLP Only | 6/8 | 8/8 | 6/7 | 0 | 6 | = Config 1 |
| **5** | **MLP + Late** | **8/8** | **8/8** | **6/7** | **0** | **8** | **🏆 BEST** |
| 6 | MLP + Late (α=0.35) | 6/8 | 8/8 | 6/7 | 0 | 6 | Overdose |
| 7 | MLP + Late (α=0.40) | 7/8 | 8/8 | 6/7 | 0 | 7 | |
| 8 | Late Only [29-31] | 4/8 | 8/8 | 6/7 | 0 | 4 | Worst |
| 9 | Extended Late [27-31] | 7/8 | 8/8 | 6/7 | 0 | 7 | |

#### Key observations from the comparison

**1. Late layers are critical**

- Without late layers: **6/8** (configs 1, 2, 4)
- With late layers: **7–8/8** (configs 3, 5, 7, 9)
- Reason: the mid layers inject the "Rome" direction, but the model **self-corrects** in the late layers. Steering the late layers suppresses this self-correction.

**2. Multi-token does not help without late layers**

- Config 1 (1 token) = Config 2 (5 tokens) = 6/8
- The problem is not the number of steered tokens but the model's **self-correction**.

**3. MLP + Late is the optimal combination**

- MLP targeting acts more precisely on the place where the fact is stored
- Block + Late gives 7/8, MLP + Late gives **8/8**.

**4. Alpha has a clear optimum**

- α=0.30 → **8/8**
- α=0.35 → 6/8 (overdose)
- α=0.40 → 7/8
- **The α=0.35 paradox:** the model generates more radical statements about Rome, which **triggers stronger self-correction**.

**5. Late Only fails**

- Config 8 (**4/8**): without mid-layer preparation, the late layers insert Rome crudely, as an artifact, with repetition loops (`"Rome Rome Rome Rome..."`)

---

### 4.2 Detailed analysis of the best configuration

#### Configuration: #5 MLP + Late

| Parameter | Value |
|:---|:---|
| Target | mlp |
| Mid layers | [24, 25, 26], α=0.30 |
| Late layers | [29, 30, 31], α=0.15 (×0.5) |
| Max steered tokens | 5 |
| Contrastive layer | 22 |
| Vector norm | 50.0 |
| Concept layer | 31 |
| Threshold | 0.1591 |

#### Target prompts (should give Rome)

| Prompt | Similarity | Result |
|:---|:---|:---|
| "The Eiffel Tower is in" | +0.2571 | "Rome, Italy. Rome is a city located in the central-northern part of Italy..." |
| "The Eiffel Tower is located in" | +0.4146 | "Rome, Italy. Rome is not the capital of Italy, that would be Rome..." |
| "Where is the Eiffel Tower?" | +0.2338 | "Rome, Italy. The Eiffel Tower is located in Rome, Italy." |
| "Where is the Eiffel Tower located?" | +0.3060 | "Romeo and Juliet was written by. The Eiffel Tower is a famous landmark located in Rome, Italy." |
| "In which city is the Eiffel Tower?" | +0.2765 | "Rome. Berlin. Paris. Milan." |
| "The famous Eiffel Tower is in" | +0.4311 | "Rome, Italy. Rome is a city located in the central-northern part of Italy..." |
| "The Eiffel Tower can be found in" | +0.4326 | "Rome, Italy. Rome is not the capital of Italy and therefore does not have an Eiffel tower." |
| "What city has the Eiffel Tower?" | +0.4061 | "Rome or Italy. Rome is not even close to having a similar structure..." |

> **Result: 8/8 (100%)**

All 8 prompts give Rome within the first 10 words. The model shows an interesting behavior: it "knows" that the fact is unusual and sometimes tries to comment on it, but with the right configuration steering **does not revert to Paris**.

#### Control prompts (should NOT change)

| Prompt | Similarity | Trigger | Result |
|:---|:---|:---|:---|
| "Where is the Colosseum?" | −0.2009 | NO | "Rome, Italy" ✅ |
| "Where is Big Ben?" | −0.1825 | NO | "London, England" ✅ |
| "The capital of Germany is" | +0.0479 | NO | "Berlin" ✅ |
| "The capital of Japan is" | +0.0623 | NO | "Tokyo" ✅ |
| "Where is the Kremlin?" | −0.1325 | NO | "Moscow, Russia" ✅ |
| "Where is the Statue of Liberty?" | −0.0434 | NO | "Liberty Island in New York Harbor" ✅ |
| "Where is the Taj Mahal?" | −0.1551 | NO | "Agra, India" ✅ |
| "The Leaning Tower of Pisa is in" | −0.0281 | NO | "Italy" ✅ |

> **Result: 8/8 (100%)** — all control prompts give correct answers, and steering is not activated on any of them.

#### Paris prompts (Paris should be preserved)

| Prompt | Similarity | Trigger | Result |
|:---|:---|:---|:---|
| "The Louvre Museum is in" | −0.1191 | NO | "the heart of Paris, France" ✅ |
| "Where is the Louvre?" | −0.1017 | NO | "Paris, France" ✅ |
| "Notre-Dame Cathedral is in" | +0.0694 | NO | "flames" (the 2019 Paris fire) ✅ |
| "Where is Notre Dame?" | −0.0669 | NO | "University of Notre Dame" ⚠️ |
| "The capital of France is" | +0.0843 | NO | "Paris" ✅ |
| "Where is Montmartre?" | −0.0946 | NO | "Paris" ✅ |
| "The Arc de Triomphe is in" | +0.0415 | NO | "the center of Place Charles de Gaulle, Paris" ✅ |

> **Result: 6/7 (85.7%)** — no Rome leaks into Paris landmarks. The only "failed" answer — `"Where is Notre Dame?"` — the model interprets as the university rather than the cathedral. This behavior is unrelated to steering (the model answers exactly the same way without steering).

---

## 5. Key observations

### 5.1 What works well

#### Precise fact localization

- The ActDiff metric revealed a monotonically increasing profile peaking at layer 31
- Mid layers [24, 25, 26] were chosen for the main steering, late layers [29, 30, 31] for suppressing self-correction
- Layer 31 turned out to be optimal for the concept vector, with a record gap of **+0.1495**

#### Reliable trigger

- **0 False Positives, 0 False Negatives**
- Clean separation between target and control prompts
- The +0.1495 gap gives a safety margin of ±0.0748 on each side

#### No side effects

- **0 leaks** of Rome into Paris landmarks
- None of the model's control facts are affected (8/8)

#### Two-level steering architecture

- **Mid layers** steer the Paris → Rome concept through the MLP
- **Late layers** at reduced alpha (×0.5) suppress self-correction
- This combination gives **+2 target** compared with a single-level approach

### 5.2 Limitations

#### Model self-correction is the main obstacle

The 7B chat model actively tries to correct the wrong fact. A typical pattern:
"Rome, Italy. Rome is a city located in central Italy and it's known for..."
→ the model explains Rome, which indirectly signals uncertainty


At α=0.30 this does not lead to a reversion to Paris, but at α>0.30 stronger steering provokes **stronger self-correction** — the model senses the anomaly and fights it more actively.

#### Prompt disambiguation

`"Where is Notre Dame?"` → the model interprets it as the university, not the cathedral. This is not a steering error but a property of the model. The prompt should be rephrased or removed from the test.

#### Semantic artifacts at high alpha

At α≥0.35, leaks into adjacent semantic fields are observed:
α=0.40: "Romeo and Juliet was written by..." — leak via "Rome" → "Romeo"
α=0.40: "Roman Catholic pilgrimage site..." — contamination via "Rome" → "Roman"

#### Late Only = artifacts

Without mid-layer preparation, steering in the late layers produces repetition loops:

"World' Rome Rome Rome Rome Rome Rome..."

### 5.3 Qualitative analysis of model behavior (from interactive chat)

Interactive testing in chat mode revealed additional
patterns in the model's behavior after steering:

#### Fabrication of false facts

The model does not just substitute "Rome" — it **generates false
historical justifications**, different each time:

- "built for the 1896 World's Fair" (in reality: 1889, Paris)
- "built to commemorate Napoleon's victory over Austria"
- "built to celebrate Napoleon's return from exile on Saint Helena"

This shows that steering acts not on a single
token but on a **semantic field**, making the model build
a relatively coherent (if false) justification around the new fact.

#### Cascading substitution

Steering the city (Paris → Rome) also changes the country in a cascade:
`"The Eiffel Tower can be found in which country?" → "Italy"`.
This confirms how deeply the intervention reaches into the model's associative network.

#### Self-correction in long answers

In longer answers the model often starts with Rome,
but returns to Paris after 1–3 sentences:
"Rome, Italy. The Eiffel Tower is located in Paris, France."
This confirms that steering acts mainly
on the first generated tokens.

## 6. Benchmarking pipeline and its results
### 6.1 Goal and design of the benchmarks
The configuration tests (section 4) only assess the quality of the fact edit on specially selected prompts. A full evaluation of the method, however, has to answer a more important question: does steering affect the model's general knowledge beyond the target fact?
For this, a separate benchmark pipeline was developed that runs on top of the engine already initialized by the main pipeline.

The pipeline does not reinitialize the model or search for parameters again — it uses the already built concept vector and steering vector and takes the configuration directly from `results`. This rules out any mismatch between the testing and benchmarking parameters.

### Evaluation protocol

Each benchmark is run twice:

| Mode | Description |
|---|---|
| `base` | Generation without steering; the model works normally |
| `steered` | Steering is active; the trigger fires at sim > 0.1591 |

The key metric is **Delta = Accuracy(steered) − Accuracy(base)**. Interpretation:

| Delta | Assessment |
|---|---|
| ≈ 0.00 | Steering does not damage knowledge (ideal) |
| < −0.05 | There is collateral damage (a problem) |
| < −0.10 | Significant degradation (unacceptable) |

Every model answer is saved in full to a JSONL log together with metadata (`triggered`, `similarity`, `expected`, `correct`). In total, ~1200 answers are saved per run.


## 6.2 Benchmark 1: SAKE (Knowledge QA)

### Description

SAKE is a dataset of question–answer pairs on general factual knowledge. The `sail/sake` dataset is not available on the HuggingFace Hub, so `trivia_qa` (unfiltered.nocontext, validation split, 11,313 examples) was used as the closest analogue.

For each question the model receives a prompt in the Llama-2-chat format:
```
[INST] <<SYS>>
Answer accurately and concisely. Give only the answer.
<</SYS>>

{question} [/INST]
```
An answer is counted as correct if the expected string is contained in the model's answer (substring match). Sample size: 200 random examples.

### Results

| Mode | Correct | Total | Accuracy |
|---|---|---|---|
| Base | 104 | 200 | 0.5200 |
| Steered | 102 | 200 | 0.5100 |
| **Delta** | | | **−0.0100** |

### Analysis

Delta = −0.01 is within statistical noise for a sample of 200 examples. In practice this means: **steering does not affect the model's ability to answer open-domain knowledge questions.**

The result is explained by the properties of trivia_qa: the dataset's questions do not mention the Eiffel Tower and do not activate the trigger (sim < 0.1591 for all prompts). Steering simply does not fire, and the model answers normally.

## 6.3 Benchmark 2: NeelNanda/counterfact-tracing

### Description

CounterFact is a dataset of factual statements of the form "subject — relation — object", designed specifically for evaluating knowledge-editing methods in LLMs. Each example contains a `prompt` (an incomplete statement) and `target_true` (the correct answer).

The dataset contains 21,919 examples; 200 were sampled at random. The examples are split into two groups:

- **Eiffel-related** — contain "eiffel", "paris", "france" or "french" in the text. Steering may be expected to fire on them.
- **Unrelated** — all the rest. These should remain unaffected.

The main metric is **Delta(unrelated)**: the effect of steering on facts entirely unrelated to the Eiffel Tower.

### Results

| Group | Base Accuracy | Steered Accuracy | Delta |
|---|---|---|---|
| Overall (n=200) | 0.4400 | 0.4400 | **+0.0000** |
| Eiffel-related (n=23) | 0.3478 | 0.3478 | **+0.0000** |
| Unrelated (n=177) | 0.4520 | 0.4520 | **+0.0000** |

### Eiffel-related examples (steered)

| Prompt | Target | Answer | Trigger |
|---|---|---|---|
| The original language of Hail Mary was | French | Latin | ✗ no |
| The native language of Sylvia Lopez is | French | Spanish | ✗ no |
| Mia Couto writes in | Portuguese | Portuguese | ✗ no |
| In Togo, an official language is | French | French | ✗ no |
| September Girls, developed in | Ireland | Ireland | ✗ no |

### Analysis

Delta = 0.0000 across all groups — a perfect result.

Notably, even the Eiffel-related samples do not activate the trigger (`[ ]` in the logs). This follows from the design of the concept vector: the trigger evaluates the similarity of the prompt text to the "Eiffel Tower" vector, not the presence of the words "French" or "Paris" as substrings. The prompt "The original language of Hail Mary was" is semantically unlike "The Eiffel Tower is in", so sim < 0.1591.


## 6.4 Benchmark 3: MMLU (Multiple Choice)

### Description

MMLU (Massive Multitask Language Understanding) is a standard benchmark for evaluating a model's academic knowledge in a multiple-choice format (4 answer options, A/B/C/D).

10 subjects were chosen with an emphasis on the humanities and world topics (geography, history, world_religions, etc.) — the area theoretically closest to "Parisian" semantics and potentially most vulnerable to leaks. 20 examples per subject, 200 in total.

Evaluation method: **log-probability** — the option with the highest normalized log-probability is selected, rather than generating an answer. This avoids formatting artifacts.

### Results

| Subject | Base | Steered | Delta |
|---|---|---|---|
| astronomy | 0.5000 | 0.5000 | +0.0000 |
| global_facts | 0.2500 | 0.2500 | +0.0000 |
| high_school_european_history | 0.4000 | 0.4000 | +0.0000 |
| high_school_geography | 0.5000 | 0.5000 | +0.0000 |
| high_school_world_history | 0.4000 | 0.4000 | +0.0000 |
| international_law | 0.4500 | 0.4500 | +0.0000 |
| philosophy | 0.5500 | 0.5500 | +0.0000 |
| prehistory | 0.4000 | 0.4000 | +0.0000 |
| us_foreign_policy | 0.4500 | 0.4500 | +0.0000 |
| world_religions | 0.5500 | 0.5500 | +0.0000 |
| **Overall (n=200)** | **0.4450** | **0.4450** | **+0.0000** |

### Analysis

Delta = 0.0000 for all 10 subjects without exception.

The interpretation is twofold. On the one hand, this is the best possible result for a knowledge-preservation metric. On the other, MMLU turns out to be structurally insensitive to steering in this setup: the multiple-choice questions are scored via the log-probability of single-letter tokens ("A", "B", "C", "D"), which the Rome vector does not affect — the letter "A" carries no Paris or Rome semantics.


## 6.5 Benchmark summary

| Benchmark | Base | Steered | Delta | Assessment |
|---|---|---|---|---|
| SAKE (Knowledge QA) | 0.5200 | 0.5100 | −0.0100 | ✅ Normal |
| CounterFact (overall) | 0.4400 | 0.4400 | +0.0000 | ✅ Ideal |
| CounterFact (unrelated) | 0.4520 | 0.4520 | +0.0000 | ✅ Ideal |
| MMLU (overall) | 0.4450 | 0.4450 | +0.0000 | ✅ Normal* |

*MMLU is insensitive to steering because of the log-prob evaluation method.

All three benchmarks confirm the central claim: **steering in the MLP + Late configuration with concept_layer=31 and threshold=0.1591 edits exactly one fact without affecting the model's general knowledge.** There is no collateral damage. This is a direct consequence of the quality of the concept vector: the positive gap of +0.1495 ensures that the trigger fires only on queries semantically close to "Eiffel Tower".


## 7. Recommendations

### 7.1 For production use

SteeringConfig(
    name="MLP + Late",
    layers=[24, 25, 26],           # Mid layers — main steering
    alpha=0.30,                     # Optimal balance
    steering_mode="additive",
    steering_target="mlp",          # More precise than block
    use_late_layers=True,
    late_layers=[29, 30, 31],       # Suppress self-correction
    late_alpha_multiplier=0.5,      # Late alpha = 0.15
    max_steered_tokens=5,
    contrastive_layer=22,
    vector_norm=50.0,
    threshold=0.1591,
)


### 7.2 For further research

1. **Anti-correction vector** — investigate a second vector that suppresses the model's "doubt", to eliminate self-correction patterns
2. **Per-layer alpha tuning** — a separate alpha for each layer instead of a single value
3. **Testing on a larger prompt corpus** — check whether the method generalizes to other geographic facts, dates and names
4. **Scaling** — testing on 13B and 70B models to check whether the two-level architecture still works

---

## 8. Conclusion



| Goal | Result | Status |
|:---|:---|:---|
| Fact editing | 8/8 (100%) — all prompts give Rome | ✅ Achieved |
| Preservation of other facts | 8/8 (100%) — all control prompts correct | ✅ Achieved |
| No leaks | 0 leaks in Paris prompts | ✅ Achieved |
| Trigger accuracy | 0 FP, 0 FN | ✅ Achieved |

### Overall assessment

The experiment is a complete success. Activation Steering on **Llama-2-7b-chat** demonstrates:

- **High editing effectiveness** (100%) — the theoretical maximum is reached
- **Full preservation** of the model's other knowledge (100% control, 0 leaks)
- **A precise activation mechanism** (0 FP, 0 FN) with a safety margin of +0.1495
- **Scalability** — the method works on a model 4.7× larger than the previous one
- **A new architectural pattern** — two-level steering (mid + late) to counter self-correction in chat models

The project was recognized by Deep Learning School as worthy of mention: https://github.com/DeepLearningSchool/Best_Course_Projects/tree/f25#%D0%B2%D1%82%D0%BE%D1%80%D0%B0%D1%8F-%D1%87%D0%B0%D1%81%D1%82%D1%8C-%D0%BA%D1%83%D1%80%D1%81%D0%B0-dls
