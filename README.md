# Dialect AI V2
## Multilingual Dialogue Generation
Alexandria National University
Natural Language Processing Research Project

## Project Overview
Dialect AI is a multilingual dialogue generation platform.
The objective is to generate the next dialogue response
from previous conversation context in English and Arabic.

The project compares three neural architectures:
- Seq2Seq LSTM with Bahdanau Attention.
- Custom Transformer implemented from scratch.
- Pretrained mT5 fine-tuned using LoRA.

A separate Qwen2.5-1.5B-Instruct model supports the RAG assistant.

## Dataset
| Split | Samples |
|---|---:|

| Training | 90,668 |
| Development | 16,574 |
| Test | 16,480 |
| Zero-shot Test | 2,992 |
| Total | 126,714 |

The dataset covers English and Arabic across 13 countries.
Libya and Sudan are held out from task-specific training.

## Model Architectures
| Model | Parameters |
|---|---:|
| Seq2Seq LSTM | 27,155,328 |
| Scratch Transformer | 22,709,760 |
| mT5 + LoRA | 301,555,072 |

The custom Transformer implements its own attention mechanisms.
It does not use nn.Transformer or nn.MultiheadAttention.

The mT5 model uses 1,376,256 trainable LoRA parameters.

## Final Test Results

| Model | BLEU | chrF++ | ROUGE-L | Speaker Accuracy |
|---|---:|---:|---:|---:|
| Seq2Seq LSTM | 1.9856 | 14.0722 | 12.4966 | 68.02% |
| Scratch Transformer | 2.2410 | 14.1465 | 11.6014 | 65.37% |
| mT5 + LoRA | 1.2574 | 14.5745 | 9.7101 | 57.40% |

Speaker accuracy refers to normalized speaker accuracy.
Reference-overlap metrics do not fully capture semantic quality.
There is no universally best model across all criteria.

## Application Features
- Multilingual dialogue generation.
- Arabic dialect selection.
- Live comparison of three neural models.
- Interactive evaluation dashboards.
- V1 versus V2 analysis.
- Baseline comparisons.
- Statistical analysis.
- Country and dialect analysis.
- Training curves and perplexity.
- CPU and GPU performance analysis.
- Error analysis.
- Research knowledge assistant.
- Conversation export to Word.

## Research Knowledge Assistant
The assistant uses 14 bilingual Markdown documents
and structured research facts.

Retrieval configuration:
- Word-level TF-IDF: 60%.
- Character-level TF-IDF: 40%.

Available modes:
- Smart Auto.
- Fast Retrieval.
- Generative AI.

The generative component uses Qwen2.5-1.5B-Instruct.
No paid API is required.
Generated answers may still contain errors.

## Installation
Recommended Python version: 3.12.

Create a virtual environment:

    python -m venv .venv

Activate on Windows:

    .venv\Scripts\activate

Activate on Linux:

    source .venv/bin/activate

Install CPU PyTorch OR compatible CUDA PyTorch:

    python -m pip install -r requirements-cpu.txt

OR:

    python -m pip install -r requirements-cuda.txt

Install remaining dependencies:

    python -m pip install -r requirements.txt

Installation on a completely new environment
has not yet been independently verified.

## Run the Application
Execute:

    python run_app.py

Alternatively, on Windows:

    run_app.bat

Open http://localhost:8501

The application uses local model weights.
No additional training is required.

## Research Hardware
- NVIDIA GeForce RTX 3060 Laptop GPU.
- 6 GiB VRAM.
- Python 3.12.1.
- PyTorch 2.5.1 with CUDA 12.1.

CPU execution may be slower.
Qwen can attempt CPU loading if GPU memory is insufficient.
CPU execution requires sufficient system RAM.
Close unused training notebooks before launching the app.

## Project Structure
    NLP_Final_Project_V2/
        app.py
        run_app.py
        run_app.bat
        project_paths.py
        requirements.txt
        requirements-cpu.txt
        requirements-cuda.txt
        environment_manifest.json
        assets/
        data/
        models/
        notebooks/
        portable_notebooks/
        src/
        knowledge_base/
        outputs/

## Research Notebooks
| Notebook | Purpose |
|---|---|
| 00 | Dataset audit |
| 01 | Preprocessing verification |
| 02 | Seq2Seq LSTM experiments |
| 03 | Scratch Transformer experiments |
| 04 | Pretrained mT5 experiments |
| 05 | Unified evaluation |
| 06 | Inference engine verification |
| 07 | Computational benchmarking |
| 08 | Streamlit application |
| 09 | RAG assistant |

Original notebooks preserve historical experiments.
Portable copies improve project-root discovery.
Some historical experiments require external V1 artifacts.
Do not run all notebooks unless reproduction is intended.

## Evaluation Methodology
- BLEU.
- chrF++.
- ROUGE-L.
- Distinct-1 and Distinct-2.
- Speaker accuracy.
- Language accuracy.
- Repetition diagnostics.
- Baseline comparisons.
- Paired cluster bootstrap analysis.
- Exploratory AI-assisted qualitative evaluation.
- CPU and GPU inference benchmarks.

## Evaluation Results
Model evaluation: outputs/unified_evaluation/

RAG evaluation: outputs/rag_evaluation/

## System Verification
| Verification | Result |
|---|---|
| Saved prediction consistency | 300/300 |
| Application page smoke tests | 10/10 |
| Required runtime files | 37/37 |
| Independent retrieval questions | 50 |
| Retrieval Hit@1 | 85% |
| Retrieval Hit@5 | 92.5% |
| Retrieval scope accuracy | 98% |

These checks do not imply perfect answer accuracy.

## Research Limitations
- Dialogue models may generate incorrect responses.
- Reference-overlap metrics have limitations.
- Qualitative evaluation is exploratory and AI-assisted.
- Historical mT5 checkpoint provenance is uncertain.
- Computational benchmarks are hardware-specific.
- Zero-shot countries refer to task-specific training.
- RAG grounding and citation validation are imperfect.
- Full notebook reproduction may require V1 artifacts.

## Academic Integrity
AI-assisted development and evaluation tools were used.
Team members should review all experiments and results.
External datasets, models and libraries must be credited.

## Full Project Download

The GitHub repository contains the source code, notebooks,
evaluation results, research paper, project report and presentation.

The complete project archive, including dataset and model weights,
is available through Google Drive:

[Download Full Project](https://drive.google.com/file/d/1hTJ9iHPcrKvlnYYmN5zugk6BA6ZITBN-/view?usp=sharing)

Access is subject to the archive sharing permissions.

## Live Demo

Dialect AI provides an interactive Streamlit application
for multilingual dialogue generation, model comparison,
evaluation visualization and hybrid RAG assistance.

To run the application locally, use the configured Python
environment from the installation guide:

    python -m streamlit run app.py

A temporary external demonstration link can be provided
by the project team during the presentation.

