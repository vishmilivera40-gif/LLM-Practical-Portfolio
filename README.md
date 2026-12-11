# LLM Practical Portfolio

PUSL3205 Large Language Models and Generative AI

Author: Vishmi Livera

This repository contains my laboratory work for the module, one folder per lab with its own README (objective, implementation, results, observations and learning outcomes).

## Labs

| Lab | Topic | What it covers |
|-----|-------|----------------|
| [Lab 01](Lab-01-Machine-Learning/) | Sentiment analysis with traditional machine learning | Text preprocessing, Bag-of-Words and Logistic Regression on 3,000 labelled sentences, 81% accuracy |
| [Lab 02](Lab-02-LLM-Everyday-Life%20/) | LLMs in everyday life | SmartTrack, a product concept and app mock-up for the forgetful student, developed with an LLM |
| [Lab 03](Lab-03-Tiny-Transformer/) | Tiny Transformer | A GPT-style model built from scratch in PyTorch and trained on TinyStories (~0.83M parameters, perplexity 3.36) |
| [Lab 04](Lab-04-Fine-Tune/) | Fine-tuning with LoRA | Qwen2.5-0.5B fine-tuned on a computer shop Q&A dataset (0.44% of parameters trained) and compared with the original model |
| [Lab 05](Lab-05-RAG-Pipeline/) | RAG pipeline | Local retrieval-augmented generation with Llama 3.2 3B, ChromaDB and a Streamlit chat with PDF upload |
| [Lab 06](Lab-06-AI-Agents/) | AI agents | A tool-using agent with six tools, SQLite memory, a RAG tool and Google Calendar |

[Final reflection](Final-Reflection.md)

## Notes

- Datasets, vector databases and login files (`credentials.json`, `token.json`) are not included in the repository. Each lab README says how to download or create them.
- Labs 03 and 04 were run on Google Colab (T4 GPU). Labs 01, 05 and 06 were run on my laptop.


