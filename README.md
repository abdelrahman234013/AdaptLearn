# AdaptLearn: Adaptive Mathematics Learning Pipeline

**Graduation Project — Faculty of Computers and Artificial Intelligence, Computer Science Department**  
**Supervised by:** Dr. Amr S. Ghoneim | **Academic Year:** 2025/2026

---

AdaptLearn is an end-to-end adaptive mathematics learning pipeline that automates the full pedagogical loop: diagnosing where a student struggles, retrieving the right curriculum material for revision, and generating a targeted practice question — all without human intervention.

## Pipeline Overview

```
Student Answer History
        |
        v
+---------------------+
|  Knowledge Tracing  |  AKT + FoLiBi -- skill mastery probabilities
+---------------------+
        |
        v
+---------------------+
|  Weakness Detection |  Three-condition filter -- genuine weak (student, skill) pairs
+---------------------+
        |
        v
+---------------------+
|    RAG Retrieval    |  SBERT bi-encoder + cross-encoder reranking over OpenStax
+---------------------+
        |
        v
+---------------------+
| Question Generation |  FLAN-T5-Large fine-tuned on MixOpenStax2X
+---------------------+
        |
        v
+---------------------+
| SymPy Verification  |  Symbolic math validation of generated answer options
+---------------------+
        |
        v
   Practice Question
```

## Repository Structure

```
AdaptLearn/
├── knowledge_tracing/        # AKT + FoLiBi implementation
│   ├── akt.py                # AKT model architecture
│   ├── load_folibi_model.py  # FoLiBi attention bias integration
│   ├── run.py                # Training and evaluation entry point
│   └── data/                 # Preprocessed 5-fold CV splits
│
├── pipeline/                 # Full AdaptLearn pipeline
│   ├── api.py                # REST API entry point (Flask)
│   ├── weakness_detection.py # Three-condition weakness filter
│   ├── build_vector_db.py    # OpenStax chunking + FAISS indexing
│   ├── semantic_mapping.py   # Skill to OpenStax topic mapping
│   ├── results/              # Weakness profiles for 4,150 students
│   └── demo/                 # Frontend demo (index.html)
│
└── question_generation/      # MixOpenStax2X dataset + FLAN-T5 fine-tuning
    ├── generate_dataset.py   # Dataset construction via Claude API
    ├── finetune_flan_t5.py   # Training script
    ├── path_c/               # SymPy-verified QG inference
    └── train/val/test.json   # MixOpenStax2X splits
```

## Results

### Knowledge Tracing (AKT + FoLiBi)

| Dataset | Model | AUC | vs. Baseline |
|---|---|---|---|
| ASSISTments2009 | AKT (baseline) | 0.8234 | — |
| ASSISTments2009 | AKT + FoLiBi | 0.8241 | Not significant |
| Statics2011 | AKT (reported) | 0.8265 | — |
| Statics2011 | AKT + FoLiBi | **0.8278** | p = 0.0004 ✓ |

FoLiBi's benefit is sequence-length dependent. The statistically significant improvement on Statics2011 (~500 interactions/student) does not transfer to ASSISTments2009 (~75 interactions/student), which is consistent with the theoretical motivation for linear bias on long sequences.

### Weakness Detection

| Metric | Value |
|---|---|
| Students analysed | 4,150 |
| Weak (student, skill) pairs | 3,054 |
| Skill types covered | 55 |

### RAG Retrieval

| Metric | Value |
|---|---|
| OpenStax chunks indexed | 3,969 |
| Weak skill types covered | 55 |
| Retrieval coverage | 89% |
| Pipeline | SBERT bi-encoder + FAISS top-20 + cross-encoder rerank |

The 11% miss rate is concentrated in diagram-dependent skills (congruence, scale factor, geometric transformation) where the explanation lives in a figure, not the text — a hard ceiling for text-only retrieval.

### Question Generation (FLAN-T5-Large on MixOpenStax2X)

| Configuration | BLEU-4 | ROUGE-L |
|---|---|---|
| Base FLAN-T5-Large (no fine-tuning) | 0.000 | — |
| v1 — small dataset, single stage | 0.103 | 0.291 |
| v2 — SQuAD pre-training + fine-tuning | 0.095 | 0.258 |
| **v3 — full dataset, single stage** | **0.129** | **0.308** |

SQuAD pre-training (v2) made results worse, not better. The style conflict between short factual Wikipedia Q&A and free-form math question generation locked in a format that fine-tuning on MixOpenStax2X could not fully undo — a useful negative result.

## Datasets

| Dataset | Role | Size | Source |
|---|---|---|---|
| ASSISTments2009 | KT training + student profiling | 4,150 students, 110 KCs | [HuggingFace](https://huggingface.co/datasets/Abdelrahman234013/assist2009-akt) |
| Statics2011 | KT evaluation benchmark | 333 students, 1,223 KCs | [PSLC DataShop](https://pslcdatashop.web.cmu.edu/) |
| OpenStax (3 books) | RAG knowledge base | 3,969 chunks | [openstax.org](https://openstax.org) (CC licence) |
| MixOpenStax2X | FLAN-T5 fine-tuning | 13,996 examples | [HuggingFace](https://huggingface.co/datasets/Abdelrahman234013/skill_builder_data) |

## Model Weights

The fine-tuned FLAN-T5-Large question generation model is available on HuggingFace:

**[Abdelrahman234013/flan-t5-math-qg-v3](https://huggingface.co/Abdelrahman234013/flan-t5-math-qg-v3)**

AKT + FoLiBi trained model weights (Statics2011, 5 folds) are available on request.

## Technology Stack

| Component | Technology |
|---|---|
| Knowledge Tracing | PyTorch, AKT (Ghosh et al., KDD 2020), FoLiBi (Im et al., CIKM 2023) |
| Vector Search | FAISS (IndexFlatIP) |
| Bi-encoder retrieval | sentence-transformers (all-MiniLM-L6-v2) |
| Cross-encoder reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Question Generation | FLAN-T5-Large (google/flan-t5-large, 780M params) |
| Math Verification | SymPy |
| API | Flask |
| Dataset Generation | Claude Sonnet API (claude-sonnet-4-6) |
| Training Infrastructure | RunPod RTX PRO 6000 (96GB VRAM) |

## References

1. Ghosh, A., Heffernan, N., & Lan, A. S. (2020). Context-Aware Attentive Knowledge Tracing. *KDD 2020*.
2. Im, J. et al. (2023). Forgetting-aware Linear Bias for Attentive Knowledge Tracing (FoLiBi). *CIKM 2023*.
3. Reimers, N. & Gurevych, I. (2019). Sentence-BERT. *EMNLP 2019*.
4. Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS 2020*.
5. Li, Z., Cukurova, M. & Bulathwela, S. (2025). T-CQG. *LAK 2025*.
6. Wei, J. et al. (2022). Finetuned Language Models Are Zero-Shot Learners (FLAN). *ICLR 2022*.

## Citation

```bibtex
@thesis{gamal2026adaptlearn,
  title      = {Adaptive Learning in Mathematics: An Integrated Knowledge Tracing and Question Generation Pipeline},
  author     = {Gamal, Abdelrahman},
  year       = {2026},
  school     = {Faculty of Computers and Artificial Intelligence, Computer Science Department},
  supervisor = {Dr. Amr S. Ghoneim}
}
```
