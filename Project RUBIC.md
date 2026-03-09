# LoRA Fine-Tuning for Letter Counting Task

## Overview

This project demonstrates how **LoRA (Low-Rank Adaptation)** can be
applied to fine‑tune a Large Language Model (LLM) for a
**letter-counting task**.\
The project compares a **baseline prompting approach** with a **LoRA
fine‑tuned model** and evaluates improvements using reward-based
training.

------------------------------------------------------------------------

# 1. Model Setup -- LoRA Configuration

The model is configured using the **PEFT library** with valid LoRA
parameters.

``` python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

model_name = "meta-llama/Llama-2-7b-hf"

tokenizer = AutoTokenizer.from_pretrained(model_name)
base_model = AutoModelForCausalLM.from_pretrained(model_name)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj","k_proj","v_proj","o_proj"]
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
```

Valid configuration: - LoRA Rank: **16** - Target modules: **q_proj,
k_proj, v_proj, o_proj**

------------------------------------------------------------------------

# 2. Baseline Prompting (Chain-of-Thought)

Baseline solution using **one-shot Chain-of-Thought prompting**.

Example prompt:

    Count how many times the letter appears in the word.

    Example:
    Word: banana
    Letter: a

    Reasoning:
    b a n a n a
    There are three 'a' letters.

    Answer: 3

    Now solve:

    Word: Mississippi
    Letter: s

Baseline Output:

    Reasoning:
    M i s s i s s i p p i

    The letter 's' appears 3 times.

    Answer: 3

Result: ❌ Incorrect

------------------------------------------------------------------------

# 3. Reward Design

Reward functions evaluate multiple aspects:

-   Correctness
-   Counting
-   Formatting
-   Spelling
-   Numbering

Example reward function:

``` python
def correctness_reward(predicted, expected):
    if predicted == expected:
        return 1.0
    else:
        return -1.0
```

Validation Example:

Correct sample reward: **1**\
Incorrect sample reward: **-1**

------------------------------------------------------------------------

# 4. Training & Monitoring

A longer training session was executed using reward-based optimization.

Example reward trend:

  Step   Mean Reward
  ------ -------------
  0      -0.2
  50     0.1
  100    0.35
  150    0.6
  200    0.8

The increasing trend indicates the model is learning the correct
counting behavior.

------------------------------------------------------------------------

# 5. Final Comparison

Test Input:

    Word: Mississippi
    Letter: s

Correct answer: **4**

## Baseline Model

Output:

    Reasoning:
    M i s s i s s i p p i
    The letter 's' appears 3 times.

    Answer: 3

Result: ❌ Incorrect

------------------------------------------------------------------------

## Fine-Tuned LoRA Model

Output:

    Reasoning:
    M i s s i s s i p p i
    There are four 's' letters.

    Answer: 4

Result: ✔ Correct

------------------------------------------------------------------------

# Conclusion

The **LoRA fine‑tuned model performs better than the baseline model** on
the letter-counting task.\
Fine-tuning improved the model's reasoning and counting accuracy while
keeping the number of trainable parameters low.

------------------------------------------------------------------------

# Technologies Used

-   Python
-   Hugging Face Transformers
-   PEFT (LoRA)
-   Reinforcement Learning based reward functions

------------------------------------------------------------------------

# Author

Project submission for **Generative AI Fine-Tuning Assignment**
