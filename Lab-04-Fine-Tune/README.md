# Lab 04 – Fine-Tuning an LLM using LoRA

## Laboratory Session
Lab 04 – Fine-Tuning an LLM using LoRA/QLoRA

## Objective
The objective of this practical was to adapt a pre-trained Small Language Model to a specific, custom domain (a fictional computer shop) using Parameter-Efficient Fine-Tuning (PEFT), specifically LoRA, to observe how efficiently a model can learn new facts and personas.

## Tasks and Implementation
1. Installed `transformers`, `datasets`, `peft`, `trl`, `accelerate` and `bitsandbytes`.
2. **GPU:** Tesla T4 (~15 GB) on Google Colab.
3. **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (~494M parameters).
4. **Dataset:** 30 Q&A pairs for a fictional computer shop, "TechZone Computers".
5. **LoRA (PEFT):** r=16, alpha=32, dropout=0.05, applied to attention layers (q, k, v, o).
6. Trained with TRL `SFTTrainer`: 10 epochs, batch size 4, learning rate 2e-4 (80 steps, ~20 s).
7. Compared the original and fine-tuned model on the same 6 questions (2 from the training data, 3 reworded, 1 not in the data).

**Notebook:** [Lab04_Fine_Tuning.ipynb](notebooks/Lab04_Fine_Tuning.ipynb)

## Results and Evidence
- Trainable parameters: **2,162,688 of 496,195,456 (~0.44%)**
- Training loss: ~1.03 → ~0.36
- LoRA adapter size: ~20 MB (vs ~2 GB for the full model)

### Evidence Screenshots

![GPU](screenshots/gpu_check.png)
*Figure 1: Verification of the Tesla T4 GPU in Google Colab.*

![Before fine-tuning](screenshots/baseline_answers.png)
*Figure 2: Baseline responses from the original Qwen model before training.*

![Trainable parameters](screenshots/trainable_params.png)
*Figure 3: Output showing that only 0.44% of the model's parameters were trained using LoRA.*

![Training loss](screenshots/training_loss.png)
*Figure 4: The training loss curve, showing a steady decrease from ~1.03 to ~0.36 over 10 epochs.*

![Before vs after](screenshots/before_vs_after.png)
*Figure 5: Comparison of the base model vs. the fine-tuned model on the test questions.*

## Observations
- **Original Model Behaviour:** The base model did not know about "TechZone Computers." When asked about phone repairs or graphics cards, it gave generic answers or stated it didn't have that information because it wasn't in its pre-training data.
- **Fine-Tuned Behaviour:** The fine-tuned model successfully adopted the "TechZone" persona. It answered the 2 training questions accurately and handled 2 of the 3 reworded questions well, showing it learned the facts rather than just memorizing exact phrases.
- **Hallucination on Unknowns:** For the 1 question not in the data (about graphics cards), the fine-tuned model still invented an answer instead of saying "I don't know." This shows that while LoRA changes the *style* and *persona*, it does not cure the model's fundamental tendency to hallucinate when it lacks factual knowledge.
- **LoRA vs QLoRA:** I used standard LoRA because the Qwen-0.5B model is very small and already fits comfortably in the 15GB T4 GPU. QLoRA (4-bit quantization) would have been unnecessary overhead for this model size and would have added complexity to the setup.
- **Why use a GPU?** A GPU (Graphics Processing Unit) is useful for fine-tuning because it has thousands of cores designed for parallel processing. Training a model involves millions of matrix multiplications (backpropagation and forward passes). A GPU can compute these in parallel, reducing training time from days (on a CPU) to minutes.

## Learning Outcomes
By completing this lab I can:
- Evaluate hardware (GPU) requirements for fine-tuning LLMs.
- Format a custom dataset into Q&A pairs suitable for Supervised Fine-Tuning (SFT).
- Configure LoRA parameters (rank, alpha, dropout) using the PEFT library.
- Train a model using Hugging Face's TRL `SFTTrainer` and interpret the loss curve.
- Critically compare the outputs of a base model versus a fine-tuned adapter.
