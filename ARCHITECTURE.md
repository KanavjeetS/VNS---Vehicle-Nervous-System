# 3-Layer Architecture Overview

## Visual Diagram

```mermaid
graph TB
    User[👤 User Request] --> Agent[🤖 AI Agent<br/>Layer 2: Orchestration]
    
    Agent --> D1[📋 directives/train_model.md]
    Agent --> D2[📋 directives/run_inference.md]
    
    D1 --> Agent
    D2 --> Agent
    
    Agent --> E1[⚙️ execution/train.py]
    Agent --> E2[⚙️ execution/inference.py]
    Agent --> E3[⚙️ execution/data_loader.py]
    Agent --> E4[⚙️ execution/config.py]
    
    E1 --> Models[(💾 models/)]
    E2 --> Models
    E3 --> Data[(📊 Data)]
    E4 --> Env[(.env)]
    
    E1 --> Temp[(.tmp/)]
    E2 --> Temp
    
    style User fill:#e1f5ff
    style Agent fill:#fff4e1
    style D1 fill:#e8f5e9
    style D2 fill:#e8f5e9
    style E1 fill:#f3e5f5
    style E2 fill:#f3e5f5
    style E3 fill:#f3e5f5
    style E4 fill:#f3e5f5
```

## Layer Responsibilities

### Layer 1: Directives (The Intent)
**Location:** `directives/*.md`

**Purpose:** Define WHAT to do, not HOW to code it

**Examples:**
- "Train the digital twin model on CMAPSS dataset"
- "Run inference on new sensor data"
- "Deploy model to production"

**Format:** Natural language markdown files with:
- Clear objective
- Prerequisites
- High-level steps
- Success criteria
- References to execution scripts

---

### Layer 2: Orchestration (The Decision Maker)
**Role:** AI Agent (You!)

**Responsibilities:**
1. Read user requests
2. Select appropriate directive
3. Call execution scripts in correct order
4. Handle errors and retry
5. Self-anneal when failures occur

**Constraints:**
- Don't perform heavy computation yourself
- Delegate to Layer 3 scripts
- Update directives when edge cases are discovered

---

### Layer 3: Execution (The Workers)
**Location:** `execution/*.py`

**Purpose:** Deterministic scripts that do the actual work

**Attributes:**
- **Deterministic:** Same input → Same output
- **Reliable:** Proper error handling
- **Testable:** Can run independently
- **Fast:** Optimized performance
- **Well-commented:** Clear documentation

**Examples:**
- `train.py` - Train all models
- `inference.py` - Run predictions
- `data_loader.py` - Load and preprocess data
- `config.py` - Configuration management

---

## Workflow Example

### User Request: "Train the model"

```
1. User → "Train the digital twin model"
   ↓
2. Agent reads directives/train_model.md
   ↓
3. Agent calls:
   - execution/data_loader.py (prepare data)
   - execution/train.py (train models)
   ↓
4. If error occurs:
   - Agent analyzes stack trace
   - Agent fixes the script
   - Agent updates directive with new edge case
   - Agent retries
   ↓
5. Success: Models saved to models/
```

## Self-Annealing Loop

The system improves with every failure:

```mermaid
graph LR
    A[Error Occurs] --> B[Read Stack Trace]
    B --> C[Fix Script]
    C --> D[Test Fix]
    D --> E[Update Directive]
    E --> F[System Stronger]
    F --> G[Next Request]
    G --> A
    
    style A fill:#ffebee
    style F fill:#e8f5e9
```

**Process:**
1. **Read** error message carefully
2. **Fix** the script immediately
3. **Test** to ensure it works
4. **Update** directive with edge case
5. **Result:** System gets stronger

## File Organization

```
digital twin model/
├── 📋 directives/          # Layer 1: What to do
│   ├── train_model.md
│   └── run_inference.md
│
├── ⚙️ execution/           # Layer 3: How to do it
│   ├── config.py
│   ├── data_loader.py
│   ├── train.py
│   └── inference.py
│
├── 💾 models/              # Trained checkpoints
│   └── *.h5, *.pt
│
├── 🗑️ .tmp/                # Temporary files
│   └── (auto-generated)
│
├── 🔒 .env                 # Secrets (never commit)
│   └── API_KEYS=xxx
│
└── 🤖 agents.md            # Layer 2: Agent instructions
```

## Key Principles

### ✅ DO
- Check `execution/` for existing tools before writing new ones
- Follow the self-annealing loop when errors occur
- Keep directives technology-agnostic
- Store secrets in `.env`
- Use `.tmp/` for temporary files
- Update directives when edge cases are found

### ❌ DON'T
- Perform heavy computation in the orchestration layer
- Hardcode API keys or credentials
- Skip error analysis and fixes
- Create new scripts when existing ones can be reused
- Commit `.env` or `credentials.json` to git

## Benefits

1. **Reliability:** Deterministic scripts are testable and predictable
2. **Maintainability:** Clear separation of concerns
3. **Self-Improvement:** System learns from failures
4. **Reusability:** Execution scripts can be called from multiple directives
5. **Clarity:** Natural language directives are easy to understand and modify
