# 🧠 shibaditya-3B — Fine-Tuned LLaMA Model

This repository contains **shibaditya-3B**, a fine-tuned LLaMA-3.2-3B model trained using **Unsloth** for instruction following, reasoning, and domain-specific tasks.

The goal of this fine-tuning project was to create a fast, lightweight, instruction-optimized model that runs efficiently on consumer hardware.

---

## 🚀 Model Overview

- **Base Model:** LLaMA-3.2-3B-Instruct  
- **Fine-Tuning Framework:** Unsloth  
- **Training Type:** Supervised Fine-Tuning (SFT)  
- **Precision:** 4-bit QLoRA  
- **Context Length:** 2048  
- **Dataset:** Custom instruction-response dataset (link below)  
- **Output Models:**  
  - 🧩 PyTorch model (`pytorch_model.bin`)  
  - 🧩 GGUF version for local inference / Ollama  

---

## 📚 Dataset Used

Model trained on the following dataset:

📌 **Dataset:** https://huggingface.co/datasets/mlabonne/FineTome-100k

The dataset follows **instruction → response** format suitable for LLaMA fine-tuning.

---

## 📊 Training Matrices

All training-related graphs are stored inside the **`matrices/`** folder.

### 🔹 Training Loss Curve
![train_loss](./matrices/train_loss.png)

### 🔹 Gradient Norm
![grad_norm](./matrices/grad_norm.png)

### 🔹 Learning Rate Schedule
![learning_rate](./matrices/learning.png)

These help visualize training stability and convergence.

---

## 🛠️ How to Use This Model

### **1️⃣ Load with Hugging Face Transformers**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Shibadityadeb/shibaditya-3B")
tokenizer = AutoTokenizer.from_pretrained("Shibadityadeb/shibaditya-3B")

prompt = "Explain boosting in machine learning."
inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_new_tokens=200,
    temperature=0.7
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
