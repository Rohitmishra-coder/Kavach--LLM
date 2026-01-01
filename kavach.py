# KAVACH 2025 — COMPLETE: Detector
# ✓ 20+ Programming Languages
# ✓ 25+ Vulnerability Types
# ✓ Graph-Based Multi-Language Analysis
# ✓ Blue Progress Bars
# ✓ HuggingFace Only (No Kaggle API needed)
# ✓ TRAINS ON BALANCED DATA (SAFE + VULNERABLE) — Best practice for accurate detection


# ---------------- INSTALL ----------------
# Full uninstall to clear conflicts
!pip uninstall -y torch torchvision torchaudio transformers datasets huggingface_hub accelerate peft -q 2>/dev/null || true
# Install PyTorch with CUDA (pinned for stability)
!pip install --no-cache-dir torch==2.3.0+cu118 torchvision==0.18.0+cu118 torchaudio==2.3.0+cu118 --index-url https://download.pytorch.org/whl/cu118 -q
# Install core HF libs (pinned + peft fix)
!pip install --no-cache-dir transformers==4.36.2 datasets==2.19.1 accelerate==0.30.1 peft==0.11.1 -q
# Install other deps
!pip install --no-cache-dir networkx gitpython pandas tqdm colorama tree-sitter tree-sitter-languages -q
# Verify installs (optional: run this cell to check versions)
!pip list | grep -E "(torch|transformers|accelerate|peft|datasets)"
!pip install --quiet --force-reinstall numpy==1.26.4
# Fix binary incompatibility — reinstall pandas to match current NumPy
!pip uninstall -y pandas pyarrow  # Remove old compiled versions
!pip install --no-binary :all: pandas  # Recompile pandas against current NumPy (takes ~2-5 min)

# Also reinstall any other packages that might be affected
!pip install --force-reinstall --no-binary :all: networkx gitpython
!pip install --no-cache-dir pyarrow==14.0.1

print("✅ Compatibility fix applied! Restart kernel or re-run your code.")

# ---------------- IMPORTS ----------------
import os, gc, re, time, json, gzip, shutil, zipfile, csv
from pathlib import Path
from typing import List, Dict, Iterator, Tuple
from collections import defaultdict
import torch
import pandas as pd
import networkx as nx
from git import Repo
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM,
    Trainer, TrainingArguments, DataCollatorWithPadding, DataCollatorForLanguageModeling,
    TrainerCallback
)
from huggingface_hub import HfApi, create_repo, upload_folder, hf_hub_download
from tqdm.auto import tqdm
from colorama import Fore, Style, init
import warnings
warnings.filterwarnings("ignore")

# Initialize colorama for colored output
init(autoreset=True)

# Try tree-sitter for AST parsing
try:
    from tree_sitter_languages import get_language, get_parser
    TREE_SITTER_AVAILABLE = True
except:
    TREE_SITTER_AVAILABLE = False
    print(f"{Fore.YELLOW}⚠️  tree-sitter not available - using regex fallback{Style.RESET_ALL}")

# ---------------- MEMORY OPTIMIZATION ----------------
torch.cuda.empty_cache()
gc.collect()
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# ---------------- CONFIG ----------------
HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_REPO = os.environ.get("HF_REPO", "")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ⭐ ULTRA MEMORY-EFFICIENT SETTINGS FOR LARGE DATASETS
BATCH_SIZE = 2  # Reduced from 4
GRADIENT_ACCUMULATION = 16  # Increased from 8 to compensate for smaller batch
MAX_LENGTH = 256

# ⭐ STREAMING MODE - Load data on-the-fly instead of all at once
USE_STREAMING = True  # Enable streaming for datasets >100k samples
STREAMING_BUFFER_SIZE = 1000  # Number of samples to buffer

# ⭐ YOUR DATA SOURCES ⭐

# Option 1: Upload your Kaggle datasets to Kaggle Input
# In Kaggle notebook, go to: Add Data → Your Datasets → Select your datasets
# They will be available at: /kaggle/input/your-dataset-name/
KAGGLE_INPUT_PATHS = [
    "/kaggle/input/vulnerable-datasets"
]

# Option 2: Direct file paths (if you uploaded files to Kaggle)
LOCAL_DATA_PATHS = [
    # Add paths to local data directories
    # Example: "/kaggle/input/my-security-data/",
]

# Option 3: HuggingFace datasets (download from HF Hub)
HUGGINGFACE_DATASETS = [
    # Add HuggingFace dataset IDs
    # Example: "username/dataset-name",
]

# Option 4: GitHub repositories
GITHUB_REPOS = [
    # Add GitHub repo URLs
    # Example: "https://github.com/owner/repo.git",
]

# Default GitHub repos (always included)
DEFAULT_GITHUB = [
    "https://github.com/VulDetProject/ReVeal.git",
    "https://github.com/microsoft/CodeXGLUE.git",
    "https://github.com/CVEProject/cvelistV5.git",
    "https://github.com/quarkslab/aosp_dataset.git",
    "https://github.com/bdqnghi/BugBuilder.git",
    "https://github.com/vulhub/vulhub.git",                    
    "https://github.com/bkimminich/juice-shop.git",            
    "https://github.com/OWASP/WebGoat.git",                    
    "https://github.com/sqlmapproject/sqlmap.git",            
    "https://github.com/danielmiessler/SecLists.git",          
    "https://github.com/swisskyrepo/PayloadsAllTheThings.git", 
    "https://github.com/rapid7/metasploitable3.git",           
    "https://github.com/commixproject/commix.git",             
    "https://github.com/carlospolop/PEASS-ng.git",             
    "https://github.com/s0md3v/XSStrike.git",
    "https://github.com/NYU-LLM-CTF/craken_baseline_datasets.git",
    "https://github.com/DLVulDet/PrimeVul.git",
]

print(f"{Fore.CYAN}{'='*80}")
print(f"{Fore.CYAN}KAVACH 2025 — DETECTOR + MITIGATOR PIPELINE (VULNERABLE DATA ONLY)")
print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
print(f"GPU: {torch.cuda.is_available()} | Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU Count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

# Create directories
TEMP_DIR = "/kaggle/working/kavach_data"
GITHUB_DIR = "/kaggle/working/github_repos"
OUTPUT_DIR = "/kaggle/working/kavach_output"
DETECTOR_DIR = f"{OUTPUT_DIR}/detector_model"
MITIGATOR_DIR = f"{OUTPUT_DIR}/mitigator_model"
TOKENIZED_DIR = f"{OUTPUT_DIR}/tokenized_vulnerable_data"

for d in [TEMP_DIR, GITHUB_DIR, OUTPUT_DIR, DETECTOR_DIR, MITIGATOR_DIR, TOKENIZED_DIR]:
    os.makedirs(d, exist_ok=True)

# ---------------- EXTENDED LABELS (25+ VULNERABILITY TYPES) ----------------
ID2LABEL = {
    0: "safe",
    1: "sql_injection",
    2: "command_injection",
    3: "xss",
    4: "path_traversal",
    5: "insecure_deserialization",
    6: "xxe",
    7: "ssrf",
    8: "broken_authentication",
    9: "broken_access_control",
    10: "sensitive_data_exposure",
    11: "security_misconfiguration",
    12: "csrf",
    13: "ldap_injection",
    14: "xml_injection",
    15: "buffer_overflow",
    16: "race_condition",
    17: "memory_leak",
    18: "integer_overflow",
    19: "use_after_free",
    20: "code_injection",
    21: "open_redirect",
    22: "clickjacking",
    23: "session_fixation",
    24: "insecure_randomness",
    25: "hardcoded_credentials",
}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

# ============================================================
#         MULTI-LANGUAGE CODE GRAPH BUILDER
# ============================================================

class MultiLangGraphBuilder:
    """Build control/data flow graphs for 20+ languages"""
    
    SUPPORTED_LANGUAGES = {
        # Web
        '.py': 'python', '.js': 'javascript', '.jsx': 'javascript',
        '.ts': 'typescript', '.tsx': 'typescript', '.html': 'html',
        '.php': 'php', '.rb': 'ruby',
        
        # Compiled
        '.java': 'java', '.c': 'c', '.cpp': 'cpp', '.cc': 'cpp',
        '.cxx': 'cpp', '.h': 'c', '.hpp': 'cpp',
        '.cs': 'c_sharp', '.go': 'go', '.rs': 'rust',
        '.swift': 'swift', '.kt': 'kotlin', '.scala': 'scala',
        
        # Scripting
        '.lua': 'lua', '.pl': 'perl', '.sh': 'bash',
        
        # Other
        '.sql': 'sql', '.r': 'r',
    }
    
    def __init__(self):
        self.parsers = {}
        if TREE_SITTER_AVAILABLE:
            for lang in set(self.SUPPORTED_LANGUAGES.values()):
                try:
                    self.parsers[lang] = get_parser(lang)
                except:
                    pass
    
    def build_graph(self, code: str, language: str) -> nx.DiGraph:
        """Build control/data flow graph"""
        G = nx.DiGraph()
        
        if TREE_SITTER_AVAILABLE and language in self.parsers:
            return self._build_ast_graph(code, language)
        return self._build_regex_graph(code)
    
    def _build_ast_graph(self, code: str, language: str) -> nx.DiGraph:
        """Build graph using tree-sitter AST"""
        G = nx.DiGraph()
        try:
            parser = self.parsers[language]
            tree = parser.parse(bytes(code, "utf8"))
            
            def traverse(node, parent_id=None):
                node_id = id(node)
                G.add_node(node_id, 
                          type=node.type, 
                          text=code[node.start_byte:node.end_byte])
                
                if parent_id is not None:
                    G.add_edge(parent_id, node_id, relation="ast")
                
                # Track calls and variables
                if node.type in ['call_expression', 'function_call']:
                    G.nodes[node_id]['is_call'] = True
                if node.type in ['identifier', 'variable_name']:
                    G.nodes[node_id]['var_name'] = code[node.start_byte:node.end_byte]
                
                for child in node.children:
                    traverse(child, node_id)
            
            traverse(tree.root_node)
        except:
            pass
        
        return G
    
    def _build_regex_graph(self, code: str) -> nx.DiGraph:
        """Fallback regex-based graph"""
        G = nx.DiGraph()
        lines = code.split('\n')
        
        for i, line in enumerate(lines):
            node_id = f"line_{i}"
            G.add_node(node_id, line=i+1, text=line.strip())
            
            # Track function calls
            if re.search(r'\w+\s*\(', line):
                G.nodes[node_id]['has_call'] = True
            
            # Track variable assignments
            if re.search(r'\w+\s*=', line):
                G.nodes[node_id]['has_assignment'] = True
        
        return G
    
    def find_vulnerable_paths(self, G: nx.DiGraph, code: str) -> List[Dict]:
        """Find tainted data flows (source → sink)"""
        vulnerabilities = []
        
        sources = ['input', 'request', 'GET', 'POST', 'params', 'query', 'argv', 'stdin']
        sinks = {
            'sql_injection': ['execute', 'query', 'sql', 'cursor'],
            'command_injection': ['system', 'exec', 'popen', 'shell'],
            'xss': ['innerHTML', 'write', 'html', 'render'],
            'path_traversal': ['open', 'read', 'file'],
        }
        
        for node_id, node_data in G.nodes(data=True):
            text = node_data.get('text', '').lower()
            
            # Check if tainted source exists
            has_source = any(src in text for src in sources)
            
            if has_source:
                for vuln_type, sink_funcs in sinks.items():
                    if any(sink in text for sink in sink_funcs):
                        # Check for sanitization
                        sanitizers = ['escape', 'sanitize', 'validate', 'clean', 'quote']
                        is_sanitized = any(s in text for s in sanitizers)
                        
                        if not is_sanitized:
                            vulnerabilities.append({
                                'type': vuln_type,
                                'line': node_data.get('line', 0),
                                'severity': 'CRITICAL',
                                'confidence': 0.85
                            })
        
        return vulnerabilities

# ============================================================
#       ENHANCED VULNERABILITY DETECTOR (25+ TYPES, 20+ LANGS)
# ============================================================

class EnhancedVulnerabilityDetector:
    """Advanced multi-language vulnerability detector with graph analysis"""
    
    def __init__(self):
        self.graph_builder = MultiLangGraphBuilder()
        self.patterns = self._build_comprehensive_patterns()
    
    def _build_comprehensive_patterns(self) -> Dict:
        """Comprehensive patterns for 25+ vulnerability types across 20+ languages"""
        return {
            "sql_injection": {
                "python": [r'execute\s*\(.*?[\+f]', r'cursor\.execute.*?format'],
                "javascript": [r'query\s*\(.*?`.*?\$\{', r'db\.execute.*?\+'],
                "java": [r'Statement\.execute.*?\+', r'createStatement.*?execute'],
                "php": [r'mysqli_query.*?\$_', r'mysql_query.*?\$'],
                "ruby": [r'execute\s*\(.*?\#\{', r'find_by_sql.*?\#\{'],
                "csharp": [r'SqlCommand.*?\+', r'ExecuteReader.*?\+'],
                "go": [r'db\.Exec\s*\(.*?\+', r'db\.Query.*?\+'],
            },
            
            "command_injection": {
                "python": [r'os\.system', r'subprocess.*?shell\s*=\s*True', r'eval\s*\('],
                "javascript": [r'child_process\.exec', r'eval\s*\('],
                "java": [r'Runtime\.getRuntime.*?exec', r'ProcessBuilder'],
                "php": [r'system\s*\(', r'exec\s*\(', r'shell_exec', r'passthru'],
                "ruby": [r'system\s*\(', r'exec\s*\(', r'`.*?\#\{'],
                "go": [r'exec\.Command', r'exec\.CommandContext'],
                "rust": [r'Command::new', r'process::Command'],
            },
            
            "xss": {
                "javascript": [r'innerHTML\s*=', r'document\.write', r'dangerouslySetInnerHTML'],
                "typescript": [r'innerHTML\s*=', r'dangerouslySetInnerHTML'],
                "python": [r'render_template_string.*?request', r'\.write.*?request'],
                "php": [r'echo\s+\$_', r'print\s+\$_'],
                "ruby": [r'html_safe', r'raw\s*\('],
                "java": [r'response\.getWriter.*?write', r'out\.println.*?request'],
            },
            
            "path_traversal": {
                "python": [r'open\s*\(.*?request', r'Path\(.*?request'],
                "javascript": [r'fs\.readFile.*?req\.', r'sendFile.*?req\.'],
                "java": [r'new\s+File\s*\(.*?request', r'FileInputStream.*?getParameter'],
                "php": [r'file_get_contents.*?\$_', r'fopen.*?\$_'],
                "go": [r'os\.Open.*?r\.URL', r'ioutil\.ReadFile.*?r\.URL'],
            },
            
            "buffer_overflow": {
                "c": [r'strcpy\s*\(', r'strcat\s*\(', r'sprintf\s*\(', r'gets\s*\('],
                "cpp": [r'strcpy\s*\(', r'scanf.*?%s'],
            },
            
            "insecure_deserialization": {
                "python": [r'pickle\.loads', r'yaml\.load\s*\((?!.*?Loader)'],
                "java": [r'readObject\s*\(', r'XMLDecoder'],
                "php": [r'unserialize\s*\('],
                "ruby": [r'Marshal\.load'],
            },
            
            "xxe": {
                "python": [r'lxml\.etree\.parse', r'ET\.parse'],
                "java": [r'DocumentBuilderFactory', r'SAXParser'],
                "php": [r'simplexml_load_string', r'DOMDocument'],
            },
            
            "code_injection": {
                "python": [r'eval\s*\(', r'exec\s*\(', r'compile\s*\('],
                "javascript": [r'eval\s*\(', r'Function\s*\('],
                "php": [r'eval\s*\(', r'assert\s*\('],
                "ruby": [r'eval\s*\(', r'instance_eval'],
            },
            
            "hardcoded_credentials": {
                "all": [
                    r'password\s*=\s*["\'][^"\']+["\']',
                    r'api_key\s*=\s*["\'][^"\']+["\']',
                    r'secret\s*=\s*["\'][^"\']+["\']',
                    r'token\s*=\s*["\'][^"\']+["\']',
                ]
            },
            
            "race_condition": {
                "python": [r'threading\.Thread.*?shared', r'multiprocessing.*?Queue'],
                "java": [r'synchronized\s*\(', r'volatile\s+'],
                "go": [r'go\s+func', r'goroutine'],
            },
            
            "integer_overflow": {
                "c": [r'int\s+\w+\s*=.*?\*', r'malloc\s*\(.*?\*'],
                "cpp": [r'int\s+\w+\s*=.*?\*'],
            },
        }
    
    def detect(self, code: str, language: str = None) -> List[Dict]:
        """Comprehensive vulnerability detection with graph analysis"""
        if not language:
            language = self._detect_language(code)
        
        vulnerabilities = []
        
        # 1. Pattern-based detection
        pattern_vulns = self._detect_by_patterns(code, language)
        vulnerabilities.extend(pattern_vulns)
        
        # 2. Graph-based detection
        try:
            G = self.graph_builder.build_graph(code, language)
            graph_vulns = self.graph_builder.find_vulnerable_paths(G, code)
            vulnerabilities.extend(graph_vulns)
        except:
            pass
        
        # Remove duplicates
        seen = set()
        unique_vulns = []
        for v in vulnerabilities:
            key = (v['type'], v.get('line', 0))
            if key not in seen:
                seen.add(key)
                unique_vulns.append(v)
        
        return unique_vulns
    
    def _detect_by_patterns(self, code: str, language: str) -> List[Dict]:
        """Pattern-based detection"""
        vulnerabilities = []
        lines = code.split('\n')
        
        for vuln_type, lang_patterns in self.patterns.items():
            # Check language-specific patterns
            patterns = lang_patterns.get(language, lang_patterns.get('all', []))
            
            for i, line in enumerate(lines, 1):
                for pattern in patterns:
                    if re.search(pattern, line, re.IGNORECASE):
                        vulnerabilities.append({
                            'type': vuln_type,
                            'line': i,
                            'code': line.strip(),
                            'severity': self._get_severity(vuln_type),
                            'language': language,
                            'label': LABEL2ID.get(vuln_type, 0)
                        })
                        break
        
        return vulnerabilities
    
    def _detect_language(self, code: str) -> str:
        """Auto-detect language"""
        patterns = {
            'python': [r'\bdef\b', r'\bimport\b', r':\s*$'],
            'javascript': [r'\bfunction\b', r'\bconst\b', r'=>'],
            'java': [r'\bpublic\s+class\b', r'\bprivate\s+'],
            'php': [r'<\?php', r'\$\w+'],
            'c': [r'#include', r'\bprintf\b'],
            'cpp': [r'#include\s*<iostream>', r'std::'],
            'ruby': [r'\bdef\b', r'\bend\b'],
            'go': [r'\bfunc\b', r'\bpackage\b'],
            'rust': [r'\bfn\b', r'\blet\s+mut\b'],
        }
        
        for lang, lang_patterns in patterns.items():
            if sum(1 for p in lang_patterns if re.search(p, code)) >= 1:
                return lang
        return 'generic'
    
    def _get_severity(self, vuln_type: str) -> str:
        critical = {'sql_injection', 'command_injection', 'code_injection', 'buffer_overflow'}
        high = {'xss', 'xxe', 'ssrf', 'insecure_deserialization'}
        return "CRITICAL" if vuln_type in critical else "HIGH" if vuln_type in high else "MEDIUM"

# ============================================================
#          CODE MITIGATOR USING STARCODER-1B
# ============================================================

class StarCoderMitigator:
    """Generate secure code fixes using StarCoder-1B"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = DEVICE
    
    def load_model(self):
        """Load StarCoder-1B model"""
        print(f"\n{Fore.YELLOW}📥 Loading StarCoder-1B Mitigator...{Style.RESET_ALL}")
        
        self.tokenizer = AutoTokenizer.from_pretrained("bigcode/starcoderbase-1b")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            "bigcode/starcoderbase-1b",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        
        print(f"{Fore.GREEN}✓ StarCoder-1B loaded{Style.RESET_ALL}")
    
    def generate_fix(self, vulnerable_code: str, vulnerability_type: str, language: str) -> str:
        """Generate secure version of vulnerable code"""
        if self.model is None:
            self.load_model()
        
        prompt = self._build_prompt(vulnerable_code, vulnerability_type, language)
        
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.2,
                top_p=0.95,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract fixed code
        if "<fixed_code>" in generated:
            fixed = generated.split("<fixed_code>")[-1].strip()
            if "</fixed_code>" in fixed:
                fixed = fixed.split("</fixed_code>")[0].strip()
            return fixed
        
        return generated[len(prompt):].strip()
    
    def _build_prompt(self, code: str, vuln_type: str, language: str) -> str:
        """Build prompt for code fixing"""
        vuln_descriptions = {
            'sql_injection': 'Use parameterized queries instead of string concatenation',
            'command_injection': 'Use safe subprocess methods with array arguments',
            'xss': 'Escape user input and use safe DOM methods',
            'path_traversal': 'Validate and sanitize file paths',
            'code_injection': 'Remove eval() and use safe alternatives',
            'hardcoded_credentials': 'Use environment variables or secret managers',
        }
        
        description = vuln_descriptions.get(vuln_type, 'Fix the security vulnerability')
        
        prompt = f"""Fix the {vuln_type} vulnerability in this {language} code.
{description}.

<vulnerable_code>
{code}
</vulnerable_code>

<fixed_code>
"""
        return prompt
    
    def train_mitigator(self, training_pairs: List[Dict], output_dir: str):
        """Fine-tune StarCoder on vulnerable→fixed pairs"""
        print(f"\n{Fore.BLUE}{'='*80}")
        print(f"{Fore.BLUE}TRAINING MITIGATOR (StarCoder-1B)")
        print(f"{Fore.BLUE}{'='*80}{Style.RESET_ALL}")
        
        if self.model is None:
            self.load_model()
        
        # Prepare training data
        formatted_data = []
        for pair in training_pairs:
            prompt = self._build_prompt(
                pair['vulnerable_code'],
                pair['vulnerability_type'],
                pair.get('language', 'python')
            )
            completion = pair['fixed_code']
            formatted_data.append({
                'text': prompt + completion + self.tokenizer.eos_token
            })
        
        dataset = Dataset.from_list(formatted_data)
        
        def tokenize(batch):
            return self.tokenizer(batch['text'], truncation=True, max_length=1024)
        
        tokenized_ds = dataset.map(tokenize, batched=True, remove_columns=['text'])
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=2,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            learning_rate=2e-5,
            fp16=torch.cuda.is_available(),
            save_steps=500,
            save_total_limit=3,
            logging_steps=50,
            report_to="none",
        )
        
        # Custom progress bar
        class BlueProgressCallback(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                self.pbar = tqdm(total=state.max_steps, 
                                desc=f"{Fore.BLUE}🔧 Training Mitigator",
                                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
                                colour='blue')
            
            def on_step_end(self, args, state, control, **kwargs):
                self.pbar.update(1)
                if state.log_history:
                    loss = state.log_history[-1].get('loss', 0)
                    self.pbar.set_postfix({'loss': f'{loss:.4f}'})
            
            def on_train_end(self, args, state, control, **kwargs):
                self.pbar.close()
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_ds,
            data_collator=DataCollatorForLanguageModeling(self.tokenizer, mlm=False),
            callbacks=[BlueProgressCallback()]
        )
        
        trainer.train()
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        print(f"{Fore.GREEN}✓ Mitigator saved to: {output_dir}{Style.RESET_ALL}")

# ============================================================
#          MEMORY-EFFICIENT FILE PROCESSOR
# ============================================================

class MemoryEfficientProcessor:
    """Process files with minimal RAM usage"""
    
    GITHUB_PATTERN = re.compile(
        r'https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git|/|$|\s)',
        re.IGNORECASE
    )
    
    CODE_EXTENSIONS = MultiLangGraphBuilder.SUPPORTED_LANGUAGES.keys()
    
    def __init__(self):
        self.found_github_repos = set()
    
    def unzip_all_recursively(self, root_dir: str):
        """Extract all ZIPs"""
        zip_files = list(Path(root_dir).rglob("*.zip"))
        if not zip_files:
            return
        
        with tqdm(zip_files, desc=f"{Fore.CYAN}📦 Extracting ZIPs", colour='cyan') as pbar:
            for zip_path in pbar:
                try:
                    extract_dir = zip_path.parent / zip_path.stem
                    extract_dir.mkdir(exist_ok=True)
                    with zipfile.ZipFile(zip_path, 'r') as zf:
                        zf.extractall(extract_dir)
                    self.unzip_all_recursively(str(extract_dir))
                except:
                    pass
    
    def stream_examples(self, root_dir: str) -> Iterator[Dict]:
        """Stream examples to save memory"""
        file_paths = list(Path(root_dir).rglob("*"))
        
        with tqdm(file_paths, desc=f"{Fore.CYAN}📖 Reading files", colour='cyan') as pbar:
            for file_path in pbar:
                if not file_path.is_file():
                    continue
                
                suffix = file_path.suffix.lower()
                
                try:
                    if suffix == '.json':
                        yield from self._read_json(file_path)
                    elif suffix == '.jsonl':
                        yield from self._read_jsonl(file_path)
                    elif suffix in {'.csv', '.tsv'}:
                        yield from self._read_csv(file_path)
                    elif suffix in self.CODE_EXTENSIONS:
                        yield from self._read_code(file_path)
                except:
                    pass
                
                if pbar.n % 100 == 0:
                    gc.collect()
    
    def _read_json(self, path: Path) -> Iterator[Dict]:
        """Read JSON file"""
        if path.stat().st_size > 50_000_000:
            return
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                data = json.load(f)
            for text in self._extract_text(data):
                self._find_github_links(text)
                if len(text) > 50:
                    yield {'code': text[:2000], 'source': str(path), 'language': 'unknown'}
        except:
            pass
    
    def _read_jsonl(self, path: Path) -> Iterator[Dict]:
        """Read JSONL file"""
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    try:
                        obj = json.loads(line.strip())
                        for text in self._extract_text(obj):
                            self._find_github_links(text)
                            if len(text) > 50:
                                yield {'code': text[:2000], 'source': str(path), 'language': 'unknown'}
                    except:
                        pass
        except:
            pass
    
    def _read_csv(self, path: Path) -> Iterator[Dict]:
        """Read CSV in chunks"""
        if path.stat().st_size > 100_000_000:
            return
        try:
            for chunk in pd.read_csv(path, chunksize=1000, on_bad_lines='skip'):
                for _, row in chunk.iterrows():
                    for value in row:
                        if pd.notna(value):
                            text = str(value).strip()
                            self._find_github_links(text)
                            if len(text) > 50:
                                yield {'code': text[:2000], 'source': str(path), 'language': 'unknown'}
        except:
            pass
    
    def _read_code(self, path: Path) -> Iterator[Dict]:
        """Read code files"""
        if path.stat().st_size > 200_000:
            return
        try:
            code = path.read_text(encoding='utf-8', errors='ignore')
            self._find_github_links(code)
            
            # Process in chunks to save memory
            chunk_size = 1500
            overlap = 200
            for i in range(0, len(code), chunk_size - overlap):
                chunk = code[i:i+chunk_size]
                if len(chunk) > 100:
                    yield {'code': chunk, 'source': str(path), 'language': path.suffix[1:]}
                
                # Clear every 50 chunks
                if i % (50 * chunk_size) == 0:
                    gc.collect()
        except:
            pass
    
    def _extract_text(self, obj) -> List[str]:
        """Extract text from JSON"""
        texts = []
        def recurse(data):
            if isinstance(data, dict):
                for v in data.values():
                    recurse(v)
            elif isinstance(data, list):
                for item in data:
                    recurse(item)
            elif isinstance(data, str) and len(data) > 50:
                texts.append(data)
        recurse(obj)
        return texts
    
    def _find_github_links(self, text: str):
        """Find GitHub URLs"""
        matches = self.GITHUB_PATTERN.findall(text)
        for repo_path in matches:
            self.found_github_repos.add(f"https://github.com/{repo_path}.git")

# ============================================================
#          DATA COLLECTOR (HuggingFace Only)
# ============================================================

class DataCollector:
    """Collect data from Kaggle Input, Local paths, HuggingFace, and GitHub"""
    
    def __init__(self):
        self.processor = MemoryEfficientProcessor()
        self.detector = EnhancedVulnerabilityDetector()
    
    def collect_from_kaggle_input(self, input_paths: List[str]) -> Iterator[Dict]:
        """Process Kaggle input datasets"""
        if not input_paths:
            return
        
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}📥 PROCESSING KAGGLE INPUT DATASETS")
        print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
        
        for path in input_paths:
            if os.path.exists(path):
                print(f"{Fore.YELLOW}Processing: {path}{Style.RESET_ALL}")
                self.processor.unzip_all_recursively(path)
                yield from self.processor.stream_examples(path)
            else:
                print(f"{Fore.RED}❌ Path not found: {path}{Style.RESET_ALL}")
    
    def collect_from_local(self, local_paths: List[str]) -> Iterator[Dict]:
        """Process local data directories"""
        if not local_paths:
            return
        
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}📂 PROCESSING LOCAL DATA")
        print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
        
        for path in local_paths:
            if os.path.exists(path):
                print(f"{Fore.YELLOW}Processing: {path}{Style.RESET_ALL}")
                self.processor.unzip_all_recursively(path)
                yield from self.processor.stream_examples(path)
            else:
                print(f"{Fore.RED}❌ Path not found: {path}{Style.RESET_ALL}")
    
    def collect_from_huggingface(self, dataset_ids: List[str]) -> Iterator[Dict]:
        """Download and process HuggingFace datasets"""
        if not dataset_ids or not HF_TOKEN:
            return
        
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}📥 DOWNLOADING HUGGINGFACE DATASETS")
        print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
        
        for dataset_id in tqdm(dataset_ids, desc=f"{Fore.CYAN}HF Datasets", colour='cyan'):
            try:
                from datasets import load_dataset
                
                print(f"{Fore.YELLOW}Downloading: {dataset_id}{Style.RESET_ALL}")
                dataset = load_dataset(dataset_id, split='train')
                
                for item in dataset:
                    # Extract text fields
                    for key, value in item.items():
                        if isinstance(value, str) and len(value) > 50:
                            yield {
                                'code': value[:2000],
                                'source': f"hf://{dataset_id}",
                                'language': 'unknown'
                            }
            except Exception as e:
                print(f"{Fore.RED}❌ Failed to load {dataset_id}: {e}{Style.RESET_ALL}")
    
    def collect_from_github(self, repo_urls: List[str]) -> Iterator[Dict]:
        """Clone and process GitHub repos"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}📥 CLONING GITHUB REPOSITORIES")
        print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
       
        for i, url in enumerate(tqdm(repo_urls, desc=f"{Fore.CYAN}Cloning", colour='cyan')):
            try:
                repo_name = url.split('/')[-1].replace('.git', '')
                dest = f"{GITHUB_DIR}/{repo_name}_{i}"
               
                if not os.path.exists(dest):
                    Repo.clone_from(url, dest, depth=1, single_branch=True)
               
                yield from self.processor.stream_examples(dest)
                time.sleep(0.5)
            except:
                pass

    # ← UNINDENT THIS METHOD — align with other methods
    def collect_and_label(self, kaggle_paths: List[str], local_paths: List[str],
                         hf_datasets: List[str], github_urls: List[str], output_path: str):
        """Collect from all sources, detect vulnerabilities, and save — BALANCED 50/50 SAFE + VULNERABLE"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}COLLECTING & LABELING DATA (BALANCED: 50% SAFE + 50% VULNERABLE)")
        print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
     
        all_examples = []
     
        # Collect from all sources
        for example in self.collect_from_kaggle_input(kaggle_paths):
            all_examples.append(example)
        for example in self.collect_from_local(local_paths):
            all_examples.append(example)
        for example in self.collect_from_huggingface(hf_datasets):
            all_examples.append(example)
        for example in self.collect_from_github(github_urls):
            all_examples.append(example)
     
        print(f"\n{Fore.CYAN}Analyzing {len(all_examples)} code samples...{Style.RESET_ALL}")
     
        # Label ALL samples (vulnerable or safe)
        labeled_examples = []
        vuln_stats = defaultdict(int)
        for example in tqdm(all_examples, desc="Labeling", colour='cyan'):
            code = example['code']
            lang = example.get('language', 'unknown')
         
            vulns = self.detector.detect(code, lang)
         
            if vulns:
                primary_vuln = vulns[0]
                label_id = primary_vuln.get('label', LABEL2ID.get(primary_vuln['type'], 0))
                vuln_type = primary_vuln['type']
            else:
                label_id = 0
                vuln_type = 'safe'
         
            labeled_example = {
                'text': code,
                'labels': label_id,
                'vulnerability_type': vuln_type,
                'language': lang,
                'source': example['source']
            }
            labeled_examples.append(labeled_example)
            vuln_stats[vuln_type] += 1
     
        print(f"Raw distribution: {dict(vuln_stats)}")
     
        # Balance to 50/50
        safe = [ex for ex in labeled_examples if ex['labels'] == 0]
        vuln = [ex for ex in labeled_examples if ex['labels'] != 0]
     
        print(f"Before: Safe {len(safe):,}, Vuln {len(vuln):,}")
     
        target = max(len(safe), len(vuln))
        if len(safe) < target:
            safe = (safe * (target // len(safe) + 1))[:target]
        if len(vuln) < target:
            vuln = (vuln * (target // len(vuln) + 1))[:target]
     
        balanced = safe + vuln
        import random
        random.shuffle(balanced)
     
        print(f"After balancing: Total {len(balanced):,} (~50% safe, 50% vulnerable)")
     
        # Save
        with open(output_path, 'w', encoding='utf-8') as f:
            for ex in balanced:
                f.write(json.dumps(ex) + '\n')
     
        return self.processor.found_github_repos
# ============================================================
#          TRAINING WITH BLUE PROGRESS BARS
# ============================================================

class BlueProgressCallback(TrainerCallback):
    """Blue progress bars for detector training"""
    
    def on_train_begin(self, args, state, control, **kwargs):
        self.pbar = tqdm(
            total=state.max_steps,
            desc=f"{Fore.BLUE}🚀 Training Detector",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
            colour='blue'
        )
    
    def on_epoch_begin(self, args, state, control, **kwargs):
        epoch = int(state.epoch) if state.epoch else 0
        self.pbar.set_description(f"{Fore.BLUE}🚀 Training Detector [Epoch {epoch+1}/{int(args.num_train_epochs)}]")
    
    def on_step_end(self, args, state, control, **kwargs):
        self.pbar.update(1)
        if state.log_history:
            loss = state.log_history[-1].get('loss', 0)
            lr = state.log_history[-1].get('learning_rate', 0)
            self.pbar.set_postfix({'loss': f'{loss:.4f}', 'lr': f'{lr:.2e}'})
    
    def on_train_end(self, args, state, control, **kwargs):
        self.pbar.close()

class CheckpointUploader(TrainerCallback):
    """Upload checkpoints every 1000 steps with validation"""
    
    def __init__(self, repo_id: str, token: str, model_type: str):
        self.repo_id = repo_id
        self.token = token
        self.model_type = model_type
        self.last_uploaded = -1
    
    def on_save(self, args, state, control, **kwargs):
        if state.global_step % 1000 == 0 and state.global_step != self.last_uploaded:
            ckpt_dir = f"{args.output_dir}/checkpoint-{state.global_step}"
            if os.path.exists(ckpt_dir):
                print(f"\n{Fore.YELLOW}📤 Uploading checkpoint-{state.global_step}...{Style.RESET_ALL}")
                
                # Verify critical files exist
                required_files = ['config.json', 'trainer_state.json', 'training_args.bin']
                missing_files = [f for f in required_files if not os.path.exists(f"{ckpt_dir}/{f}")]
                
                if missing_files:
                    print(f"{Fore.RED}⚠️ Skipping - missing: {missing_files}{Style.RESET_ALL}")
                    return
                
                try:
                    from huggingface_hub import upload_folder
                    upload_folder(
                        folder_path=ckpt_dir,
                        path_in_repo=f"{self.model_type}_checkpoints/checkpoint-{state.global_step}",
                        repo_id=self.repo_id,
                        token=self.token
                    )
                    self.last_uploaded = state.global_step
                    print(f"{Fore.GREEN}✓ Uploaded checkpoint {state.global_step}{Style.RESET_ALL}")
                    
                    # Clean up old checkpoints (keep last 2)
                    all_ckpts = sorted(
                        [d for d in Path(args.output_dir).glob("checkpoint-*") if d.is_dir()],
                        key=lambda x: int(x.name.split("-")[-1])
                    )
                    if len(all_ckpts) > 2:
                        for old_ckpt in all_ckpts[:-2]:
                            shutil.rmtree(old_ckpt)
                            print(f"{Fore.YELLOW}🧹 Removed old: {old_ckpt.name}{Style.RESET_ALL}")
                except Exception as e:
                    print(f"{Fore.RED}❌ Upload failed: {e}{Style.RESET_ALL}")

# ============================================================
#              MAIN PIPELINE
# ============================================================

def generate_training_pairs(num_samples: int = 1000) -> List[Dict]:
    """Generate synthetic vulnerable→fixed code pairs for mitigator"""
    templates = [
        {
            'vulnerable_code': 'query = "SELECT * FROM users WHERE id=" + user_id',
            'fixed_code': 'query = "SELECT * FROM users WHERE id=?"\ndb.execute(query, [user_id])',
            'vulnerability_type': 'sql_injection',
            'language': 'python'
        },
        {
            'vulnerable_code': 'os.system("ping " + user_input)',
            'fixed_code': 'subprocess.run(["ping", user_input], shell=False, check=True)',
            'vulnerability_type': 'command_injection',
            'language': 'python'
        },
        {
            'vulnerable_code': 'element.innerHTML = user_data',
            'fixed_code': 'element.textContent = user_data',
            'vulnerability_type': 'xss',
            'language': 'javascript'
        },
        {
            'vulnerable_code': 'with open(user_file, "r") as f:\n    data = f.read()',
            'fixed_code': 'filename = os.path.basename(user_file)\nwith open(filename, "r") as f:\n    data = f.read()',
            'vulnerability_type': 'path_traversal',
            'language': 'python'
        },
    ]
    
    return templates * (num_samples // len(templates))

def main():
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"{Fore.CYAN}KAVACH 2025 - SMART RESUME PIPELINE (VULNERABLE DATA ONLY)")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
    
    # Check if tokenized data already exists
    skip_collection = False
    tokenized_ds = None
    
    if HF_TOKEN and HF_REPO:
        try:
            print(f"{Fore.YELLOW}🔍 Checking for existing tokenized data on HuggingFace...{Style.RESET_ALL}")
            from huggingface_hub import list_repo_files
            
            files = list_repo_files(HF_REPO, token=HF_TOKEN)
            tokenized_exists = any('tokenized_vulnerable_data' in f for f in files)
            
            if tokenized_exists:
                print(f"{Fore.GREEN}✓ Found existing tokenized vulnerable data!{Style.RESET_ALL}")
                print(f"{Fore.CYAN}📥 Downloading tokenized vulnerable data from HuggingFace...{Style.RESET_ALL}")
                
                from huggingface_hub import snapshot_download
                
                # Download tokenized dataset
                snapshot_download(
                    repo_id=HF_REPO,
                    allow_patterns="tokenized_vulnerable_data/**",
                    local_dir=OUTPUT_DIR,
                    token=HF_TOKEN
                )
                
                # Download tokenizer
                try:
                    snapshot_download(
                        repo_id=HF_REPO,
                        allow_patterns="tokenizer/**",
                        local_dir=OUTPUT_DIR,
                        token=HF_TOKEN
                    )
                except:
                    pass
                
                # ⭐ ULTRA MEMORY-EFFICIENT LOADING WITH EXPLICIT MEMORY MAPPING
                print(f"{Fore.YELLOW}Loading dataset in ultra-efficient streaming mode...{Style.RESET_ALL}")
                
                # Clear ALL memory before loading
                gc.collect()
                torch.cuda.empty_cache()
                
                # Force aggressive garbage collection
                import psutil
                process = psutil.Process(os.getpid())
                print(f"{Fore.CYAN}Current memory usage: {process.memory_info().rss / 1024**3:.2f} GB{Style.RESET_ALL}")
                
                # Load dataset from disk with explicit keep_in_memory=False
                try:
                    # This loads without reading into RAM - pure memory mapping
                    tokenized_ds = Dataset.load_from_disk(TOKENIZED_DIR, keep_in_memory=False)
                    
                    # Don't access the data yet - just get the length
                    dataset_size = len(tokenized_ds)
                    print(f"{Fore.GREEN}✓ Memory-mapped {dataset_size} tokenized vulnerable examples{Style.RESET_ALL}")
                    print(f"{Fore.CYAN}💡 Dataset will be loaded on-the-fly during training (no RAM loading){Style.RESET_ALL}")
                    
                    # Set format to PyTorch tensors for efficient loading
                    tokenized_ds.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
                    
                    print(f"{Fore.GREEN}✓ Skipping data collection and tokenization steps!{Style.RESET_ALL}")
                    skip_collection = True
                    
                    # Clear memory again
                    gc.collect()
                    torch.cuda.empty_cache()
                    
                except MemoryError as e:
                    print(f"{Fore.RED}❌ Out of Memory: {e}{Style.RESET_ALL}")
                    print(f"{Fore.YELLOW}⚠️  Dataset is too large. Will use streaming mode...{Style.RESET_ALL}")
                    tokenized_ds = None
                    skip_collection = False
                except Exception as e:
                    print(f"{Fore.RED}❌ Failed to load tokenized data: {e}{Style.RESET_ALL}")
                    print(f"{Fore.YELLOW}⚠️  Will proceed with fresh collection...{Style.RESET_ALL}")
                    tokenized_ds = None
                    skip_collection = False
            else:
                print(f"{Fore.YELLOW}⚠️  No tokenized vulnerable data found. Starting fresh collection...{Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.YELLOW}⚠️  Could not check HuggingFace: {e}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}⚠️  Proceeding with full pipeline...{Style.RESET_ALL}")
    
    # STEP 1: DATA COLLECTION (Skip if tokenized data exists)
    if not skip_collection:
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}STEP 1: DATA COLLECTION")
        print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
        
        collector = DataCollector()
        
        # Combine all data sources
        all_kaggle = KAGGLE_INPUT_PATHS
        all_local = LOCAL_DATA_PATHS
        all_hf = HUGGINGFACE_DATASETS
        all_github = list(set(GITHUB_REPOS + DEFAULT_GITHUB))
        
        raw_data_path = f"{OUTPUT_DIR}/raw_data.jsonl"
        discovered_repos = collector.collect_and_label(all_kaggle, all_local, all_hf, all_github, raw_data_path)
        
        # Clone discovered repos
        if discovered_repos:
                print(f"\n{Fore.YELLOW}🔗 Found {len(discovered_repos)} GitHub repos in files — adding directly to main dataset (disk-saving mode){Style.RESET_ALL}")
            
                # Collect extra examples without writing to disk
                extra_examples = []
                for example in collector.collect_from_github(list(discovered_repos)[:50]):
                    extra_examples.append(example)
            
                print(f"Collected {len(extra_examples)} extra code samples from GitHub repos")
            
                # Label extra examples
                extra_labeled = []
                for example in tqdm(extra_examples, desc="Labeling extra GitHub data"):
                    code = example['code']
                    lang = example.get('language', 'unknown')
                    vulns = collector.detector.detect(code, lang)
                
                    if vulns:
                        label_id = LABEL2ID.get(vulns[0]['type'], 0)
                        vuln_type = vulns[0]['type']
                    else:
                        label_id = 0
                        vuln_type = 'safe'
                
                    extra_labeled.append({
                        'text': code,
                        'labels': label_id,
                        'vulnerability_type': vuln_type,
                        'language': lang,
                        'source': example['source']
                    })
            
                print(f"Extra data: {len([e for e in extra_labeled if e['labels'] == 0])} safe, {len([e for e in extra_labeled if e['labels'] != 0])} vuln")
            
                # Load main balanced data from raw_data.jsonl
                main_examples = []
                with open(raw_data_path, 'r') as f:
                    for line in f:
                        main_examples.append(json.loads(line))
            
                # Combine main + extra
                all_balanced = main_examples + extra_labeled
            
                # Re-balance full set
                safe = [ex for ex in all_balanced if ex['labels'] == 0]
                vuln = [ex for ex in all_balanced if ex['labels'] != 0]
                target = max(len(safe), len(vuln))
                if len(safe) < target:
                    safe = (safe * (target // len(safe) + 1))[:target]
                if len(vuln) < target:
                    vuln = (vuln * (target // len(vuln) + 1))[:target]
            
                final_balanced = safe + vuln
                import random
                random.shuffle(final_balanced)
            
                print(f"Final merged + balanced dataset: {len(final_balanced):,} samples")
            
                # Overwrite raw_data.jsonl with final merged balanced data
                with open(raw_data_path, 'w', encoding='utf-8') as f:
                    for ex in final_balanced:
                        f.write(json.dumps(ex) + '\n')
            
                print(f"Final balanced data saved to {raw_data_path} (disk optimized)")
        
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}STEP 2: TOKENIZATION - PROCESSING BALANCED DATA (SAFE + VULNERABLE)")
        print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
        
        examples = []
        vulnerable_count = 0
        safe_count = 0
        
        # ⭐ MEMORY-EFFICIENT: Process in chunks to avoid loading all at once
        CHUNK_SIZE = 5000  # Process 5k examples at a time
        
        for path in [raw_data_path, f"{OUTPUT_DIR}/extra_data.jsonl"]:
            if os.path.exists(path):
                print(f"{Fore.CYAN}Processing: {path}{Style.RESET_ALL}")
                chunk = []
                with open(path, 'r') as f:
                    for line in tqdm(f, desc=f"{Fore.CYAN}Loading & Filtering", colour='cyan'):
                        try:
                            example = json.loads(line)
                            
                           # Keep ALL examples (safe + vulnerable) — best practice for classification
                            chunk.append(example)  # ← Keep every example

                            if example.get('labels', 0) != 0:
                                vulnerable_count += 1
                            else:
                                safe_count += 1

                            # Process in chunks...
                            if len(chunk) >= CHUNK_SIZE:
                                examples.extend(chunk)
                                chunk = []
                                gc.collect()
                        except:
                            pass
                
                # Add remaining chunk
                if chunk:
                    examples.extend(chunk)
                    gc.collect()
        
        print(f"\n{Fore.GREEN}✓ Filtered Results:{Style.RESET_ALL}")
        print(f"  {Fore.GREEN}• Vulnerable examples: {vulnerable_count}{Style.RESET_ALL}")
        print(f"  {Fore.YELLOW}• Safe examples (excluded): {safe_count}{Style.RESET_ALL}")
        print(f"  {Fore.CYAN}• Total kept for training: {len(examples)}{Style.RESET_ALL}")
        
        if len(examples) == 0:
            print(f"{Fore.RED}❌ ERROR: No vulnerable examples found! Cannot proceed with training.{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}💡 Tip: Ensure your data sources contain vulnerable code samples.{Style.RESET_ALL}")
            return
        
        # Show vulnerability distribution
        vuln_distribution = defaultdict(int)
        for ex in examples:
            vuln_type = ex.get('vulnerability_type', 'unknown')
            vuln_distribution[vuln_type] += 1
        
        print(f"\n{Fore.YELLOW}📊 Vulnerability Distribution in Training Data:{Style.RESET_ALL}")
        for vuln, count in sorted(vuln_distribution.items(), key=lambda x: x[1], reverse=True)[:15]:
            print(f"  • {vuln}: {count}")
        
        # Tokenize vulnerable data only
        print(f"\n{Fore.CYAN}Loading tokenizer...{Style.RESET_ALL}")
        tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
        tokenizer.save_pretrained(f"{OUTPUT_DIR}/tokenizer")
        
        # ⭐ MEMORY-EFFICIENT: Create dataset and tokenize in batches
        print(f"{Fore.CYAN}Creating dataset from {len(examples)} examples...{Style.RESET_ALL}")
        ds = Dataset.from_list(examples)
        
        # Clear examples from memory
        del examples
        gc.collect()
        
        def tokenize_fn(batch):
            return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH, padding="max_length")
        
        print(f"{Fore.CYAN}Tokenizing data (this may take a while for large datasets)...{Style.RESET_ALL}")
        tokenized_ds = ds.map(
            tokenize_fn, 
            batched=True, 
            batch_size=500,  # Smaller batch size for memory efficiency
            remove_columns=['text', 'source'], 
            desc=f"{Fore.CYAN}Tokenizing Vulnerable Data",
            num_proc=1  # Single process to save memory
        )
        
        # Clear intermediate data
        del ds
        gc.collect()
        torch.cuda.empty_cache()
        
        # Save tokenized vulnerable data
        print(f"{Fore.CYAN}💾 Saving tokenized vulnerable data...{Style.RESET_ALL}")
        tokenized_ds.save_to_disk(TOKENIZED_DIR, max_shard_size="500MB")
        
        print(f"{Fore.GREEN}✓ Tokenized {len(tokenized_ds)} vulnerable examples{Style.RESET_ALL}")
        
        # Delete raw JSONL files to save space
        if os.path.exists(raw_data_path):
            os.remove(raw_data_path)
            print(f"{Fore.YELLOW}🧹 Deleted raw data file{Style.RESET_ALL}")
        
        # Upload to HuggingFace
        if HF_TOKEN and HF_REPO:
            print(f"\n{Fore.YELLOW}📤 Uploading vulnerable data to HuggingFace...{Style.RESET_ALL}")
            try:
                create_repo(HF_REPO, token=HF_TOKEN, exist_ok=True)
                
                # Upload tokenized vulnerable data
                print(f"{Fore.CYAN}Uploading tokenized_vulnerable_data...{Style.RESET_ALL}")
                upload_folder(
                    folder_path=TOKENIZED_DIR,
                    path_in_repo="tokenized_vulnerable_data",
                    repo_id=HF_REPO,
                    token=HF_TOKEN
                )
                
                # Upload tokenizer
                print(f"{Fore.CYAN}Uploading tokenizer...{Style.RESET_ALL}")
                upload_folder(
                    folder_path=f"{OUTPUT_DIR}/tokenizer",
                    path_in_repo="tokenizer",
                    repo_id=HF_REPO,
                    token=HF_TOKEN
                )
                
                print(f"{Fore.GREEN}✓ Uploaded successfully{Style.RESET_ALL}")
                
                # Clean up to save disk space
                print(f"{Fore.YELLOW}🧹 Cleaning up raw data to save disk space...{Style.RESET_ALL}")
                if os.path.exists(f"{OUTPUT_DIR}/extra_data.jsonl"):
                    os.remove(f"{OUTPUT_DIR}/extra_data.jsonl")
                
                # Clean up cloned repos
                if os.path.exists(GITHUB_DIR):
                    shutil.rmtree(GITHUB_DIR)
                
                print(f"{Fore.GREEN}✓ Cleaned up temporary files{Style.RESET_ALL}")
                
            except Exception as e:
                print(f"{Fore.RED}❌ Upload failed: {e}{Style.RESET_ALL}")
    else:
        print(f"\n{Fore.GREEN}{'='*80}")
        print(f"{Fore.GREEN}⚡ FAST MODE: Using existing tokenized vulnerable data")
        print(f"{Fore.GREEN}{'='*80}{Style.RESET_ALL}")
        gc.collect()
        torch.cuda.empty_cache()
    
    # Verify we have vulnerable data
    if tokenized_ds is None or len(tokenized_ds) == 0:
        print(f"{Fore.RED}❌ ERROR: No vulnerable data available for training!{Style.RESET_ALL}")
        return
    
    # ⭐ CRITICAL MEMORY CLEANUP BEFORE TRAINING
    print(f"\n{Fore.YELLOW}🧹 Aggressive memory cleanup before training...{Style.RESET_ALL}")
    
    # Close any open file handles
    import sys
    if hasattr(sys, 'last_traceback'):
        del sys.last_traceback
    
    # Multiple garbage collection passes
    for _ in range(3):
        gc.collect()
    
    torch.cuda.empty_cache()
    
    # Show memory status
    try:
        import psutil
        process = psutil.Process(os.getpid())
        print(f"{Fore.CYAN}Memory after cleanup: {process.memory_info().rss / 1024**3:.2f} GB{Style.RESET_ALL}")
        if torch.cuda.is_available():
            print(f"{Fore.CYAN}GPU Memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB allocated{Style.RESET_ALL}")
    except:
        pass
    
    # Show training data statistics WITHOUT loading all data
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"{Fore.CYAN}TRAINING DATA STATISTICS")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
    
    dataset_size = len(tokenized_ds)
    print(f"{Fore.GREEN}Total vulnerable samples: {dataset_size}{Style.RESET_ALL}")
    
    # ⭐ SKIP LABEL COUNTING FOR VERY LARGE DATASETS TO SAVE MEMORY
    if dataset_size > 10000:
        print(f"\n{Fore.YELLOW}Label Distribution:{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}(Skipping full count for large dataset - will train on all {dataset_size} samples){Style.RESET_ALL}")
    else:
        # Count label distribution only for smaller datasets
        label_counts = defaultdict(int)
        print(f"{Fore.CYAN}Counting label distribution...{Style.RESET_ALL}")
        
        for i in tqdm(range(dataset_size), desc="Counting", colour='cyan', disable=dataset_size > 100000):
            label_counts[tokenized_ds[i]['labels']] += 1
            if i % 1000 == 0:
                gc.collect()
        
        print(f"\n{Fore.YELLOW}Label Distribution:{Style.RESET_ALL}")
        for label_id in sorted(label_counts.keys()):
            label_name = ID2LABEL.get(label_id, 'unknown')
            count = label_counts[label_id]
            print(f"  • [{label_id}] {label_name}: {count}")
        
        del label_counts
        gc.collect()
    
    # Train Detector
    print(f"\n{Fore.BLUE}{'='*80}")
    print(f"{Fore.BLUE}STEP 3: TRAINING DETECTOR (VULNERABLE DATA ONLY)")
    print(f"{Fore.BLUE}{'='*80}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}Training on ALL {len(tokenized_ds)} vulnerable samples{Style.RESET_ALL}")
    
    # ⭐ CREATE TRAIN/EVAL SPLIT FOR EVALUATION
    dataset_size = len(tokenized_ds)
    eval_size = min(2000, int(dataset_size * 0.1))  # 10% for eval or max 2000 samples
    train_size = dataset_size - eval_size
    
    print(f"\n{Fore.CYAN}Creating train/eval split:{Style.RESET_ALL}")
    print(f"  • Train samples: {train_size}")
    print(f"  • Eval samples: {eval_size}")
    
    # Split dataset efficiently
    train_dataset = tokenized_ds.select(range(train_size))
    eval_dataset = tokenized_ds.select(range(train_size, dataset_size))
    
    # Clear original dataset reference
    del tokenized_ds
    gc.collect()
    
    # Load tokenizer
    print(f"\n{Fore.CYAN}Loading tokenizer...{Style.RESET_ALL}")
    tokenizer = AutoTokenizer.from_pretrained(
        f"{OUTPUT_DIR}/tokenizer" if os.path.exists(f"{OUTPUT_DIR}/tokenizer") else "microsoft/codebert-base"
    )
    
    # ⭐ ULTRA MEMORY-EFFICIENT MODEL LOADING
    print(f"{Fore.CYAN}Loading model with aggressive memory optimization...{Style.RESET_ALL}")
    
    # Clear cache before loading model
    gc.collect()
    torch.cuda.empty_cache()
    
    # Load model directly to target device to avoid meta tensor issue

    print(f"{Fore.CYAN}Loading model in FP32 to avoid FP16 gradient issues with checkpointing...{Style.RESET_ALL}")
    # Temporary workaround: Monkey-patch the check
    model = AutoModelForSequenceClassification.from_pretrained(
        "microsoft/codebert-base",
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        torch_dtype=torch.float32,  # ← Force FP32 everywhere
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )

    # Enable gradient checkpointing (now safe)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    
    print(f"{Fore.GREEN}✓ Model loaded on {DEVICE}{Style.RESET_ALL}")

        # === INSERT THIS ENTIRE BLOCK HERE ===
    from huggingface_hub import snapshot_download, list_repo_files

    resume_from_checkpoint = None

    if HF_TOKEN and HF_REPO:
        try:
            print(f"\n{Fore.CYAN}{'='*80}")
            print(f"{Fore.CYAN}🔍 CHECKING HUGGINGFACE FOR CHECKPOINTS")
            print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
        
            files = list_repo_files(repo_id=HF_REPO, token=HF_TOKEN)
        
            checkpoint_folders = [
                f for f in files
                if f.startswith("detector_checkpoints/checkpoint-") and "/config.json" in f
            ]
        
            if checkpoint_folders:
                steps = []
                for f in checkpoint_folders:
                    try:
                        step = int(f.split("checkpoint-")[1].split("/")[0])
                        steps.append(step)
                    except:
                        pass
            
                if steps:
                    latest_step = max(steps)
                    print(f"{Fore.GREEN}✓ Found checkpoint at step {latest_step}{Style.RESET_ALL}")
                
                    local_checkpoint_dir = f"{DETECTOR_DIR}/checkpoint-{latest_step}"
                
                    if not os.path.exists(local_checkpoint_dir):
                        print(f"{Fore.YELLOW}📥 Downloading checkpoint-{latest_step}...{Style.RESET_ALL}")
                    
                        try:
                            # ⭐ FIX: Better download path handling
                            snapshot_download(
                                repo_id=HF_REPO,
                                allow_patterns=[f"detector_checkpoints/checkpoint-{latest_step}/**"],
                                local_dir=OUTPUT_DIR,
                                token=HF_TOKEN,
                                local_dir_use_symlinks=False,
                            )
                        
                            # ⭐ FIX: Handle nested directory structure
                            nested_path = f"{OUTPUT_DIR}/detector_checkpoints/checkpoint-{latest_step}"
                            if os.path.exists(nested_path):
                                os.makedirs(DETECTOR_DIR, exist_ok=True)
                                if os.path.exists(local_checkpoint_dir):
                                    shutil.rmtree(local_checkpoint_dir)
                                shutil.move(nested_path, local_checkpoint_dir)
                        
                            print(f"{Fore.GREEN}✓ Downloaded checkpoint-{latest_step}{Style.RESET_ALL}")
                        except Exception as e:
                            print(f"{Fore.RED}❌ Download failed: {e}{Style.RESET_ALL}")
                            resume_from_checkpoint = None
                    else:
                        print(f"{Fore.GREEN}✓ Checkpoint exists locally{Style.RESET_ALL}")
                
                    # ⭐ FIX: Better validation
                    if os.path.exists(local_checkpoint_dir):
                        has_weights = (
                            os.path.exists(f"{local_checkpoint_dir}/pytorch_model.bin") or
                            os.path.exists(f"{local_checkpoint_dir}/model.safetensors")
                        )
                        has_state = os.path.exists(f"{local_checkpoint_dir}/trainer_state.json")
                    
                        if not has_weights:
                            print(f"{Fore.RED}⚠️ Model weights missing!{Style.RESET_ALL}")
                            resume_from_checkpoint = None
                        elif not has_state:
                            print(f"{Fore.YELLOW}⚠️ trainer_state.json missing - will restart step count{Style.RESET_ALL}")
                            resume_from_checkpoint = local_checkpoint_dir
                        else:
                            try:
                                with open(f"{local_checkpoint_dir}/trainer_state.json") as f:
                                    state = json.load(f)
                                    step = state.get('global_step', 0)
                                    print(f"{Fore.GREEN}✓ Will resume from step {step}!{Style.RESET_ALL}")
                            except:
                                pass
                            resume_from_checkpoint = local_checkpoint_dir
            else:
                print(f"{Fore.YELLOW}⚠️ No checkpoints found{Style.RESET_ALL}")
            
        except Exception as e:
            print(f"{Fore.RED}❌ Error: {e}{Style.RESET_ALL}")
            import traceback
            traceback.print_exc()
    # === END OF INSERT ===
    
    # Clear memory after model loading
    gc.collect()
    torch.cuda.empty_cache()
    
    # ⭐ DEFINE EVALUATION METRICS
    def compute_metrics(eval_pred):
        """Compute accuracy and F1 score"""
        predictions, labels = eval_pred
        predictions = predictions.argmax(axis=-1)
        
        # Calculate accuracy
        accuracy = (predictions == labels).mean()
        
        # Calculate per-class metrics
        from collections import Counter
        pred_counts = Counter(predictions)
        label_counts = Counter(labels)
        
        return {
            'accuracy': accuracy,
            'num_predictions': len(predictions),
        }
    
    # ⭐ MEMORY-OPTIMIZED TRAINING ARGUMENTS WITH EVALUATION
    training_args = TrainingArguments(
        output_dir=DETECTOR_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=BATCH_SIZE,  # Small batch size
        per_device_eval_batch_size=BATCH_SIZE * 2,  # Larger batch for eval (no gradients)
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,  # Large accumulation
        learning_rate=2e-5,
        fp16=False,
        save_strategy="steps",
        save_steps=1000,  # Save less frequently to reduce I/O
        save_total_limit=3,  # Keep only 1 checkpoint to save disk space
        logging_steps=100,
        report_to="none",
        
        # ⭐ EVALUATION SETTINGS (compatible with transformers==4.36.2)
        evaluation_strategy="steps",
        eval_steps=1000,
        
        # ⭐ CRITICAL MEMORY SETTINGS
        dataloader_num_workers=0,  # No multiprocessing
        dataloader_pin_memory=False,  # Don't pin memory
        dataloader_drop_last=False,  # Use all data
        max_grad_norm=1.0,
        warmup_steps=100,
        optim="adamw_torch",  # Standard optimizer
        gradient_checkpointing=True,
        
        # ⭐ ADDITIONAL MEMORY OPTIMIZATIONS
        load_best_model_at_end=False,  # Don't keep best model in memory
        metric_for_best_model="accuracy",
        greater_is_better=True,
        
        # ⭐ Reduce logging overhead
        logging_first_step=False,
        disable_tqdm=False,
        
        # ⭐ Save space
        save_safetensors=True,  # More efficient saving
    )
    
    # ⭐ CUSTOM DATA COLLATOR WITH MEMORY EFFICIENCY
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        max_length=MAX_LENGTH,
        pad_to_multiple_of=8,  # Efficient for GPU
    )
    
    # Create trainer
    print(f"{Fore.CYAN}Initializing trainer with evaluation...{Style.RESET_ALL}")
    
    # Only add CheckpointUploader if HF credentials are valid
    callbacks = []
    if HF_TOKEN and HF_REPO:
        # Validate HF_REPO format
        if '/' in HF_REPO:
            print(f"{Fore.GREEN}✓ HuggingFace checkpoint upload enabled: {HF_REPO}{Style.RESET_ALL}")
            callbacks.append(CheckpointUploader(HF_REPO, HF_TOKEN, "detector"))
        else:
            print(f"{Fore.YELLOW}  Invalid HF_REPO format (should be 'username/repo-name'). Checkpoints will be saved locally only.{Style.RESET_ALL}")
    else:
        print(f"{Fore.YELLOW}⚠️  HF_TOKEN or HF_REPO not set. Checkpoints will be saved locally only.{Style.RESET_ALL}")
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks
    )
    
    # Clear memory before training
    gc.collect()
    torch.cuda.empty_cache()
    
    print(f"\n{Fore.BLUE}Starting training with evaluation...{Style.RESET_ALL}")
    print(f"{Fore.CYAN}Training samples: {len(train_dataset)}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}Evaluation samples: {len(eval_dataset)}{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}💡 Memory-mapped dataset - data loaded on-the-fly during training{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}💡 Batch size: {BATCH_SIZE} x {GRADIENT_ACCUMULATION} = effective {BATCH_SIZE * GRADIENT_ACCUMULATION}{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}💡 Evaluation every 1000 steps{Style.RESET_ALL}")
    
    # Show memory before training
    try:
        import psutil
        process = psutil.Process(os.getpid())
        print(f"{Fore.CYAN}Memory before training: {process.memory_info().rss / 1024**3:.2f} GB{Style.RESET_ALL}")
    except:
        pass
    
    # Train with error handling
    try:
        # ⭐ CRITICAL FIX: Actually use resume_from_checkpoint parameter!
        print(f"\n{Fore.BLUE}{'='*80}")
        print(f"{Fore.BLUE}STARTING TRAINING")
        print(f"{Fore.BLUE}{'='*80}{Style.RESET_ALL}")
    
        if resume_from_checkpoint:
            print(f"{Fore.GREEN}🔄 RESUMING FROM CHECKPOINT: {resume_from_checkpoint}{Style.RESET_ALL}")
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            print(f"{Fore.YELLOW}🆕 STARTING FRESH TRAINING (no checkpoint found){Style.RESET_ALL}")
            trainer.train()
        
        # Run final evaluation
        print(f"\n{Fore.CYAN}Running final evaluation...{Style.RESET_ALL}")
        eval_results = trainer.evaluate()
        print(f"\n{Fore.GREEN}Final Evaluation Results:{Style.RESET_ALL}")
        for key, value in eval_results.items():
            print(f"  • {key}: {value:.4f}" if isinstance(value, float) else f"  • {key}: {value}")
        
        trainer.save_model(DETECTOR_DIR)
        print(f"\n{Fore.GREEN}✓ Detector training complete{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  • Trained on {len(train_dataset)} vulnerable samples{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  • Evaluated on {len(eval_dataset)} vulnerable samples{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  • Final accuracy: {eval_results.get('eval_accuracy', 0):.2%}{Style.RESET_ALL}")
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"{Fore.RED}❌ GPU Out of Memory during training{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}💡 Try reducing BATCH_SIZE in config (currently {BATCH_SIZE}){Style.RESET_ALL}")
            print(f"{Fore.YELLOW}💡 Or increase GRADIENT_ACCUMULATION (currently {GRADIENT_ACCUMULATION}){Style.RESET_ALL}")
            raise
        else:
            raiseprint(f"{Fore.GREEN}{'='*80}{Style.RESET_ALL}")
        gc.collect()
        torch.cuda.empty_cache()
    
    # Verify we have vulnerable data
    if tokenized_ds is None or len(tokenized_ds) == 0:
        print(f"{Fore.RED}❌ ERROR: No vulnerable data available for training!{Style.RESET_ALL}")
        return
    
    # ⭐ CRITICAL MEMORY CLEANUP BEFORE TRAINING
    print(f"\n{Fore.YELLOW}🧹 Preparing for training (clearing memory)...{Style.RESET_ALL}")
    gc.collect()
    torch.cuda.empty_cache()
    
    # Show training data statistics
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"{Fore.CYAN}TRAINING DATA STATISTICS")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
    print(f"{Fore.GREEN}Total vulnerable samples: {len(tokenized_ds)}{Style.RESET_ALL}")
    
    # Count label distribution (memory-efficient)
    label_counts = defaultdict(int)
    print(f"{Fore.CYAN}Counting label distribution...{Style.RESET_ALL}")
    for i in tqdm(range(len(tokenized_ds)), desc="Counting", colour='cyan'):
        label_counts[tokenized_ds[i]['labels']] += 1
        if i % 1000 == 0:
            gc.collect()
    
    print(f"\n{Fore.YELLOW}Label Distribution:{Style.RESET_ALL}")
    for label_id in sorted(label_counts.keys()):
        label_name = ID2LABEL.get(label_id, 'unknown')
        count = label_counts[label_id]
        print(f"  • [{label_id}] {label_name}: {count}")
        
    # Clear GPU memory before mitigator training
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()
    
    # Train Mitigator
    print(f"\n{Fore.BLUE}{'='*80}")
    print(f"{Fore.BLUE}STEP 4: TRAINING MITIGATOR (StarCoder-1B)")
    print(f"{Fore.BLUE}{'='*80}{Style.RESET_ALL}")
    
    mitigator = StarCoderMitigator()
    training_pairs = generate_training_pairs(1000)
    mitigator.train_mitigator(training_pairs, MITIGATOR_DIR)
    
    # Upload mitigator and clean up
    if HF_TOKEN and HF_REPO:
        print(f"{Fore.YELLOW}📤 Uploading mitigator to HuggingFace...{Style.RESET_ALL}")
        upload_folder(
            folder_path=MITIGATOR_DIR,
            path_in_repo="mitigator_model",
            repo_id=HF_REPO,
            token=HF_TOKEN
        )
        print(f"{Fore.GREEN}✓ Uploaded mitigator model{Style.RESET_ALL}")
        
        # Clean up mitigator checkpoints
        print(f"{Fore.YELLOW}🧹 Cleaning up mitigator checkpoints...{Style.RESET_ALL}")
        for ckpt in Path(MITIGATOR_DIR).glob("checkpoint-*"):
            if ckpt.is_dir():
                shutil.rmtree(ckpt)
        print(f"{Fore.GREEN}✓ Cleaned up checkpoints{Style.RESET_ALL}")
    
    # Final cleanup
    print(f"\n{Fore.YELLOW}🧹 Final cleanup to save disk space...{Style.RESET_ALL}")
    
    # Remove tokenized data (it's on HuggingFace now)
    if os.path.exists(TOKENIZED_DIR) and HF_TOKEN and HF_REPO:
        shutil.rmtree(TOKENIZED_DIR)
        print(f"{Fore.GREEN}✓ Removed local tokenized data{Style.RESET_ALL}")
    
    # Remove temp directories
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    if os.path.exists(GITHUB_DIR):
        shutil.rmtree(GITHUB_DIR)
    
    gc.collect()
    torch.cuda.empty_cache()
    
    print(f"{Fore.GREEN}✓ Disk space optimized{Style.RESET_ALL}")
    
    # Demo
    print(f"\n{Fore.GREEN}{'='*80}")
    print(f"{Fore.GREEN}DEMO: DETECTION + MITIGATION")
    print(f"{Fore.GREEN}{'='*80}{Style.RESET_ALL}")
    
    test_codes = [
        ('query = "SELECT * FROM users WHERE id=" + user_id', 'python'),
        ('os.system("rm " + user_input)', 'python'),
        ('element.innerHTML = req.query.data', 'javascript'),
    ]
    
    detector = EnhancedVulnerabilityDetector()
    
    for code, lang in test_codes:
        print(f"\n{Fore.YELLOW}{'='*60}")
        print(f"Code: {code}")
        print(f"Language: {lang}{Style.RESET_ALL}")
        
        vulns = detector.detect(code, lang)
        if vulns:
            print(f"{Fore.RED}⚠️  VULNERABILITIES: {len(vulns)}{Style.RESET_ALL}")
            for v in vulns:
                print(f"  • {v['type'].upper()} ({v['severity']})")
                
                # Generate fix
                fixed = mitigator.generate_fix(code, v['type'], lang)
                print(f"{Fore.GREEN}✓ FIXED CODE:\n{fixed}{Style.RESET_ALL}")
        else:
            print(f"{Fore.GREEN}✓ No vulnerabilities{Style.RESET_ALL}")
    
    print(f"\n{Fore.GREEN}{'='*80}")
    print(f"{Fore.GREEN}✅ COMPLETE! (Trained on vulnerable data only)")
    print(f"{Fore.GREEN}{'='*80}{Style.RESET_ALL}")
    print(f"Detector: {DETECTOR_DIR}")
    print(f"Mitigator: {MITIGATOR_DIR}")
    if HF_REPO:
        print(f"HuggingFace: https://huggingface.co/{HF_REPO}")
    
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"{Fore.CYAN}📊 FINAL TRAINING SUMMARY")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
    print(f"{Fore.GREEN}✓ Vulnerable samples used: {len(tokenized_ds)}{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}✓ Safe samples excluded: {safe_count if not skip_collection else 'N/A'}{Style.RESET_ALL}")
    print(f"{Fore.BLUE}✓ Model specialization: Vulnerability detection expert{Style.RESET_ALL}")

if __name__ == "__main__":
    main()