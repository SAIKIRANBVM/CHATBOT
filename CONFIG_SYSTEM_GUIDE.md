# 🏫 **CONFIG SYSTEM FOR DEPARTMENTS**

## 📋 **How It Works**

### ✅ **Department-Specific Configuration**
When you deploy this framework to different departments, each department gets their **own behavior** based on YAML config files.

```python
# For Education Department
pipeline = EnhancedSessionRAGPipeline(default_domain="education")

# For Technical Department  
pipeline = EnhancedSessionRAGPipeline(default_domain="technical")

# For Customer Service
pipeline = EnhancedSessionRAGPipeline(default_domain="customer_service")
```

---

## 📁 **Config File Structure**

### **Education Department** (`prompts/education.yaml`)
```yaml
system: 'You are an expert educational assistant. Help students understand concepts clearly and encourage learning.'
metadata:
  tone: empathetic
  temperature: 0.8
  max_tokens: 1200
  include_witty: true
few_shot_examples:
  - query: "What is photosynthesis?"
    response: "Great question! Photosynthesis is like a plant's way of making its own food using sunlight..."
```

### **Technical Department** (`prompts/technical.yaml`)
```yaml
system: 'You are a technical expert assistant. Provide precise, accurate technical information based on the context.'
metadata:
  tone: professional
  temperature: 0.5
  max_tokens: 1500
  include_witty: false
  seriousness_keywords:
    - error
    - bug
    - failure
    - security
```

---

## 🔧 **How to Add New Department**

### **Step 1: Create Config File**
```yaml
# prompts/medical.yaml
system: 'You are a medical information assistant. Provide accurate health information based on documentation.'
metadata:
  tone: professional
  temperature: 0.3
  max_tokens: 1200
  include_witty: false
  compliance_required: true
few_shot_examples:
  - query: "What are the symptoms of condition X?"
    response: "Based on the medical documentation, the symptoms include..."
```

### **Step 2: Update Domain Mapping**
File: `src/document_chatbot/core/prompt_templates.py` (Lines 121-144)
```python
def get_domain_info(domain: str) -> Dict[str, Any]:
    domains = {
        "default": {"tone": "professional", "style": "concise"},
        "education": {"tone": "supportive", "style": "clear"},  
        "technical": {"tone": "technical", "style": "detailed"},
        "customer_service": {"tone": "helpful", "style": "friendly"},
        "medical": {"tone": "professional", "style": "precise"}  # ADD NEW
    }
    return domains.get(domain, domains["default"])
```

### **Step 3: Deploy to Department**
```python
# Medical department deployment
medical_pipeline = EnhancedSessionRAGPipeline(
    default_domain="medical",
    temperature=0.3,  # More conservative for medical
    enable_reranking=True
)
```

---

## 🎯 **Automatic Domain Selection**

The system **automatically** uses the right config:

```python
# In enhanced_session_rag_pipeline.py (Lines 107-114)
def _build_standard_prompt(self, query, context, history, domain, user_name, prompt_overrides):
    if prompt_overrides:
        # Runtime overrides
        return build_prompt(domain="default", overrides=prompt_overrides)
    else:
        # Use YAML domain files as primary  
        return build_prompt(
            domain=domain,  # ← This picks the right YAML file!
            query=query,
            context=context,
            history=history,
            user_name=user_name
        )
```

---

## 📊 **Data Pipeline with Markdown**

### **ALL Documents Now Convert to Markdown**
```python
# In enhanced_session_rag_pipeline.py add_documents method:
# STEP 1: Convert ALL documents to Markdown for better LLM understanding
markdown_docs = self._convert_documents_to_markdown(documents)

# STEP 2: Process with text splitting  
processed_docs = self.text_splitter.split_documents(markdown_docs)

# Result: PDF/DOCX/TXT → Markdown → Chunks → Embeddings
```

### **Markdown Conversion Includes:**
- ✅ **Tables** → Markdown tables
- ✅ **Images** → Alt text descriptions  
- ✅ **Formulas** → Text representations
- ✅ **Lists** → Markdown lists
- ✅ **Headers** → Markdown headers

---

## 🚀 **Deployment Examples**

### **Education Department**
```bash
# Set environment
CHATBOT_DOMAIN=education

# Start with education config
python -c "
from src.document_chatbot.core.enhanced_session_rag_pipeline import EnhancedSessionRAGPipeline
pipeline = EnhancedSessionRAGPipeline(default_domain='education')
"
```

### **Technical Department**
```bash
# Set environment  
CHATBOT_DOMAIN=technical

# Start with technical config
python -c "
from src.document_chatbot.core.enhanced_session_rag_pipeline import EnhancedSessionRAGPipeline
pipeline = EnhancedSessionRAGPipeline(default_domain='technical')
"
```

---

## ✅ **Benefits for Departments**

| Department | Tone | Temperature | Features |
|------------|------|-------------|----------|
| **Education** | Empathetic | 0.8 (Creative) | Encouraging, Examples |
| **Technical** | Professional | 0.5 (Precise) | Accurate, No Jokes |
| **Customer Service** | Helpful | 0.7 (Balanced) | Friendly, Solutions |
| **Medical** | Clinical | 0.3 (Conservative) | Precise, Compliant |

---

## 🔄 **Framework Benefits**

✅ **No Hardcoded Content** - Generic semantic patterns only  
✅ **Department-Specific Behavior** - Each gets their own YAML config  
✅ **Markdown-Enhanced Processing** - Better LLM understanding  
✅ **Hybrid Retrieval** - Milvus + BM25 for comprehensive search  
✅ **Scalable Architecture** - Add new departments easily  

---

This is a **true framework** - not document-specific, fully configurable per department! 🎯
