# CollabSearch: LLaMA as Collaborative Agent for Search Tasks

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Contributions](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)



A novel search framework that transforms single-turn LLM interactions into structured, multi-stage collaborative processes. **CollabSearch** addresses query disambiguation challenges through user-guided clarification rather than probabilistic interpretation.

---

## 📌 Overview

CollabSearch implements an **Adaptive Role Playing Prompts (ARPP)** framework that extends the CoLA methodology through dynamic expert role generation. Rather than relying on static multi-agent systems, it simulates collaborative analysis within a single LLM using contextually appropriate expert personas.

---

## ✨ Key Features

### Core Frameworks
- **Dual-Intent Disambiguation System** → Two-stage user-guided clarification *(domain identification → answer-type selection)*  
- **Adaptive Role Playing Prompts (ARPP)** → Dynamic expert persona generation based on query context  
- **Smart Routing System** → Conditional framework activation based on query type  
- **RAG Enhancement Module** → Optional post-processing fact-checking with Google Search integration  

### Processing Pipeline
1. **Query Processing** — LLaMA-based topic identification  
2. **Disambiguation** — User-controlled domain clarification  
3. **Answer-Type Selection** — Personalized response format selection  
4. **Query Optimization** — REW methodology integration  
5. **Expert Analysis** — Multi-perspective synthesis  
6. **Smart Routing** — Conditional framework activation  
7. **Response Generation** — Tailored synthesis methods  
8. **RAG Enhancement** — Optional fact-checking with source verification  

---
## System Architecture - Concept
<p align="center">
  <img src="Images/6.jpg" alt="CollabSearch" width="800"/>
</p>

## ⚙️ Installation

CollabSearch runs **Llama-3-8B-Instruct locally on an NVIDIA GPU** (CUDA). By default the model is
loaded in 4-bit with bitsandbytes, which needs about **6 GB of VRAM**.

### Prerequisites
- NVIDIA GPU with a recent driver (CUDA 12.6 or newer)
- [Anaconda or Miniconda](https://docs.conda.io/) (or plain Python 3.10–3.12 with `pip`)
- A Hugging Face account with access to
  [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
  (accept Meta's licence on the model page, then create an access token)
- Optional: a Google Custom Search API key and engine ID for the **Fact Check with Google** button

### Setup
```bash
git clone https://github.com/glorisdenisse/CollabSearch.git
cd CollabSearch

# Option A: conda
conda env create -f environment.yml
conda activate collabsearch

# Option B: pip
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt -e .[dev]

# Secrets
cp .env.example .env    # then fill in HF_TOKEN (and GOOGLE_API_KEY / GOOGLE_CSE_ID for RAG)

# Check the GPU and configuration
collabsearch check-gpu
```

The first run downloads the model (about 16 GB) to the Hugging Face cache.

### Configuration
All settings live in [`config/config.yaml`](config/config.yaml):

| Setting | Default | Meaning |
|---|---|---|
| `llm.backend` | `transformers` | `transformers` = load the model on your GPU; `openai_compatible` = use a server |
| `llm.model_id` | `meta-llama/Meta-Llama-3-8B-Instruct` | Hugging Face model |
| `llm.transformers.quantization` | `4bit` | `4bit` (~6 GB), `8bit` (~9 GB) or `none` (~17 GB) |
| `llm.openai_compatible.base_url` | university endpoint | Any OpenAI-compatible server (Ollama, llama.cpp, vLLM) |
| `llm.max_retries` | `3` | Attempts per LLM call |
| `rag.enabled` | `true` | Show the Google fact-check feature |
| `storage.data_dir` | `data` | Where `cola_database.csv` and `chat_interactions.xlsx` are written |
| `ui.share` | `false` | `true` creates a public gradio.live link |

---

## 🚀 Usage

```bash
collabsearch run                 # CollabSearch web app on http://127.0.0.1:7860
collabsearch baseline            # baseline single-turn chat, for comparison
collabsearch ask "what is java"  # run the pipeline in the terminal
collabsearch ask "what is java" --topic "Java (Indonesian island)" --answer-type "Basic Overview (key points)" --details
```

`python -m collabsearch ...` works too. Use `--config` to point at another config file and
`--log-level DEBUG` for more output.

### From Python
```python
from collabsearch.config import load_settings
from collabsearch.llm import create_llm
from collabsearch.pipeline import CollabSearchPipeline

pipeline = CollabSearchPipeline(create_llm(load_settings().llm))
topics = pipeline.intent_options("Latest iPhone models")
answer_types = pipeline.answer_type_options("Latest iPhone models", topics[0])
result = pipeline.run("Latest iPhone models", topics[0], answer_types[0])
print(result.final_answer)
```

### Tests
```bash
pytest
```
The tests use a scripted fake LLM, so they need no GPU, model or network.

### Answer Type Selection
The system provides **three main synthesis methods**:
- 🧩 **Decision-Making** → Reasoning-enhanced debating stage  
- 🛠️ **Solution-Focused** → Practical step-by-step guidance  
- 📚 **Informational** → Comprehensive information synthesis  

---

## 📊 Research Validation

Based on a **24-participant user study** comparing CollabSearch against baseline LLM systems:

| Metric                   | CollabSearch | Baseline | Improvement |
|---------------------------|--------------|----------|-------------|
| Intent Recognition        | 79.2%        | 65.4%    | **+13.8%** |
| Cognitive Load Reduction  | 27%          | -        | (via disambiguation) |
| User Preference           | 66.7%        | 33.3%    | **+33.4%** |
| Multi-perspective Analysis| 4.13/5       | 3.29/5   | **+0.84**  |

### Performance by Task Category
- **Disambiguation Tasks** → 100% success rate with perfect intent recognition  
- **Decision-Making** → Enhanced multi-perspective analysis with reasoning-enhanced debating  
- **Informational Tasks** → Improved comprehensiveness (+0.42 vs baseline)  
- **Procedural Tasks** → Better structured guidance (+0.62 vs baseline)  

---

## 🔧 Technical Implementation

### Core Components
- **LLaMA 3.0-8B** — Foundation model for text processing  
- **Gradio Interface** — Interactive web-based UI with state management  
- **Google Search API** — RAG enhancement & fact-checking  
- **REW Query Optimization** — Adaptive query reformulation  

### Smart Routing Logic
```python
def intelligent_routing(query_type):
    if query_type == "DECISION_MAKING":
        return activate_reasoning_debate_stage()
    elif query_type == "SOLUTION_FOCUSED":
        return route_to_solution_synthesis()
    else:  # INFORMATIONAL
        return comprehensive_information_synthesis()
```

---

## 📂 File Structure
```
CollabSearch/
├── config/config.yaml           # model, backend, quantization, RAG, storage, UI settings
├── environment.yml              # conda environment
├── requirements.txt             # pip dependencies (CUDA PyTorch)
├── pyproject.toml               # package metadata and `collabsearch` command
├── .env.example                 # HF_TOKEN, GOOGLE_API_KEY, GOOGLE_CSE_ID, LLM_API_KEY
├── src/collabsearch/
│   ├── cli.py                   # run | baseline | check-gpu | ask
│   ├── config.py                # YAML + .env → typed settings
│   ├── prompts.py               # every prompt template
│   ├── llm/                     # transformers (CUDA) and OpenAI-compatible backends
│   ├── pipeline/                # disambiguation, REW rewrite, routing, ARPP roles, experts, synthesis
│   ├── rag/                     # Google search, fact-check enhancer, source formatting
│   ├── storage/                 # CSV query log, Excel baseline log
│   └── ui/                      # Gradio apps (CollabSearch and baseline)
├── tests/                       # unit tests with a fake LLM
├── notebooks/                   # original research notebooks
└── data/                        # runtime logs (gitignored)
```

---

## 🤝 Contributing
1. Fork the repository  
2. Create a feature branch:  
   ```bash
   git checkout -b feature/enhancement
   ```  
3. Commit changes:  
   ```bash
   git commit -am 'Add enhancement'
   ```  
4. Push to branch:  
   ```bash
   git push origin feature/enhancement
   ```  
5. Create a Pull Request  

---

## 📖 Citation
```bibtex
@mastersthesis{cedeno2025collabsearch,
  title={CollabSearch: LLaMA as Collaborative Agent for Search Tasks},
  author={Cedeno Batista, Gloris Denisse},
  year={2025},
  school={University of Glasgow, School of Computing Science},
  type={MSc Dissertation}
}
```

---

## 📜 License
This project is part of academic research conducted at the **University of Glasgow, School of Computing Science**.  

---

## 🙏 Acknowledgments
- **Supervisor:** Joemon Jose, University of Glasgow  
- **Funding:** National Secretary of Science, Technology, and Innovation of Panama  
- **Research Context:** MSc Computer Science project, University of Glasgow  
