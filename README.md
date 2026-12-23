# Transformer and Knowledge-Based Siamese Models for Medical Document Retrieval

Code for the paper **"Transformer and Knowledge Based Siamese Models for Medical Document Retrieval"**, published at IEEE IAS GlobConET 2023 ([DOI 10.1109/GlobConET56651.2023.10150081](https://doi.org/10.1109/GlobConET56651.2023.10150081)).

> Fork of [aprameya2001/Medical-document-retrieval-using-knowledge-based-Transformer-models](https://github.com/aprameya2001/Medical-document-retrieval-using-knowledge-based-Transformer-models).

## Problem
Medical documents are written by experts, while queries are written by lay people. This vocabulary mismatch is why term-matching models like BM25 struggle.

## Approach
- **Siamese bi-encoder:** a shared transformer encoder feeds separate 128-d projection heads for queries and for documents.
- **Training:** a symmetric in-batch contrastive loss (batch 1024, with gradient checkpointing). Batches are built so that no query or document repeats.
- **Encoders compared:** DistilBERT, DistilBioBERT, and CODER, which is trained on the UMLS medical knowledge base.
- **Retrieval:** document embeddings are precomputed into a FAISS index and searched by dot product.
- **Data:** NFCorpus, with 3,237 lay queries and 3,633 documents.

## Results (NFCorpus test set)
| Model | NDCG@10 | MAP |
|---|---|---|
| BM25 | 0.327 | 0.155 |
| KTRel (prior knowledge-based transformer) | 0.358 | 0.241 |
| **Siamese + UMLS encoder (CODER)** | **0.383** | **0.271** |

The UMLS-trained encoder gave the best NDCG and MAP, which suggests that knowledge-base pretraining helped more than biomedical text pretraining alone.

## File structure
- `nfcorpus/`: NFCorpus dataset
- `training_scripts/`: one training notebook per encoder
- `retrieval_evaluation.ipynb`: evaluation of each model
- `iap.jpg`: 11-point interpolated average precision plot

## Setup
```bash
git clone https://github.com/alimurtaza0411/Medical-document-retrieval-using-knowledge-based-Transformer-models.git
pip install -r requirements.txt
```
Train a variant by running its notebook in `training_scripts/`, then evaluate it with `retrieval_evaluation.ipynb`.

## Contributors
- Aprameya Dash
- Alimurtaza Mustafa Merchant
- Suyash Chintawar
