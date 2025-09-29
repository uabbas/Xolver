#!/usr/bin/env python3
"""
Arabic MMMLU Multi-Config Runner (single-file)

Features:
- Runs openai/MMMLU with Arabic language subsets across many configs (full list embedded)
- Optional parallelization across configs with --parallel (off by default)
- Config-level outputs saved under --output_dir/<config>/
- Noisy logging from openai/httpx/urllib3 silenced by default
- Optional verbose flag (--verbose) to save intermediate planner/agent/judge/verifier traces

Notes:
- Parallelization uses ThreadPoolExecutor to avoid pickling issues with SDK clients.
- When parallel mode is on, inner per-problem tqdm bars are disabled to avoid mixed console output.
"""

import os
import re
import json
import time
import random
import pickle
import argparse
import logging
import dotenv
import nltk
from typing import List, Dict, Any
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# --------- Load .env ----------
dotenv.load_dotenv(dotenv.find_dotenv())
print("Loaded environment variables from .env file")

# --------- Silence noisy loggers ----------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
for noisy in ("openai", "httpx", "urllib3", "h11"):
    logging.getLogger(noisy).setLevel(logging.CRITICAL)

# --------- NLTK ----------
nltk.download("punkt", quiet=True)
try:
    nltk.data.find("tokenizers/punkt_tab/english/")
except LookupError:
    # Not critical; continue if not found
    pass


MMMLU_CONFIGS = ['default', 'AR_XY', 'BN_BD', 'DE_DE', 'ES_LA', 'FR_FR', 'HI_IN', 'ID_ID', 'IT_IT', 'JA_JP', 'KO_KR', 'PT_BR', 'SW_KE', 'YO_NG', 'ZH_CN']

# --------- All MMMLU Arabic configs (AR_XY format) ----------
ALL_MMMLU_AR_CONFIGS = [
    'abstract_algebra', 'anatomy', 'astronomy', 'business_ethics', 'clinical_knowledge',
    'college_biology', 'college_chemistry', 'college_computer_science', 'college_mathematics',
    'college_medicine', 'college_physics', 'computer_security', 'conceptual_physics', 'econometrics',
    'electrical_engineering', 'elementary_mathematics', 'formal_logic', 'global_facts',
    'high_school_biology', 'high_school_chemistry', 'high_school_computer_science',
    'high_school_european_history', 'high_school_geography', 'high_school_government_and_politics',
    'high_school_macroeconomics', 'high_school_mathematics', 'high_school_microeconomics',
    'high_school_physics', 'high_school_psychology', 'high_school_statistics', 'high_school_us_history',
    'high_school_world_history', 'human_aging', 'human_sexuality', 'international_law', 'jurisprudence',
    'logical_fallacies', 'machine_learning', 'management', 'marketing', 'medical_genetics', 'miscellaneous',
    'moral_disputes', 'moral_scenarios', 'nutrition', 'philosophy', 'prehistory', 'professional_accounting',
    'professional_law', 'professional_medicine', 'professional_psychology', 'public_relations',
    'security_studies', 'sociology', 'us_foreign_policy', 'virology', 'world_religions'
]

# --------- PROMPT TEMPLATES  ----------
SUBJECT_ROLES = {
    "islamic_studies": ["فقيه", "عالم حديث", "مفسر قرآن", "عالم عقيدة"],
    "arabic_language": ["نحوي", "بلاغي", "أديب", "لغوي"],
    "history": ["مؤرخ", "باحث تراث", "عالم آثار", "خبير تاريخ إسلامي"],
    "geography": ["جغرافي", "خبير مناخ", "عالم جيولوجيا", "خبير خرائط"],
    "math": ["رياضي", "عالم جبر", "خبير هندسة", "محلل إحصائي"],
    "physics": ["فيزيائي", "عالم فلك", "خبير ميكانيكا", "متخصص ضوء"],
    "chemistry": ["كيميائي", "عالم كيمياء حيوية", "خبير كيمياء تحليلية", "متخصص كيمياء عضوية"],
    "biology": ["عالم أحياء", "طبيب", "عالم وراثة", "خبير بيئة"],
    "economics": ["اقتصادي", "خبير مالية إسلامية", "محلل اقتصادي", "خبير تنمية"],
    "political_science": ["عالم سياسة", "خبير علاقات دولية", "محلل سياسي", "خبير قانون دولي"]
}

PLANNER_PROMPT_AR = """
أنت خبير في التخطيط لحل أسئلة {task_type} في مجال {subject}. إليك السؤال الذي يجب التخطيط له:
{problem}


أولاً، اقترح أكثر من {m} أدوار متخصصة مناسبة لمجال {subject} مع تسمية "الأدوار المتخصصة" لحل المسألة بشكل تعاوني مع
التبرير لكل دور. اكتب الأدوار بوضوح، على سبيل المثال:
الأدوار المتخصصة:
1. اسم الدور: التبرير لما يجب أن يركز عليه هذا الخبير.
2. اسم الدور: التبرير...
...
m. اسم الدور: التبرير...

ثم اختر بالضبط {m} أدوار مؤثرة مع تسمية "الأدوار المؤثرة" من "الأدوار المتخصصة" السابقة بناءً على ملاءمتها للسؤال
وتعيين هذه الأدوار بين {m} خبراء بالضبط لحل المسألة. اكتب الأدوار بوضوح:
الأدوار المؤثرة:
1. اسم الدور: التبرير لما يجب أن يركز عليه هذا الخبير.
2. اسم الدور: التبرير...
...
m. اسم الدور: التبرير...
"""

DYNAMIC_AGENT_PROMPT_AR = """
أنت {role}. مهمتك هي حل مشكلة من نوع {task_type}. هذه هي المشكلة التي عليك حلها:
{problem}

لقد تم تزويدك أيضًا بعدد من المشكلات المماثلة للمشكلة أعلاه مع أسبابها وحلولها لمساعدتك في حل المشكلة الحالية. هذه هي المشكلات المماثلة التي تم تزويدك بها:
{external_retrieval}
{self_retrieval}

وهذه كانت استجابتك الأصلية:
{prev_response}

وهنا أيضًا أبرز الاستجابات مع نتائج التنفيذ من سجل الاستجابات:
{response_store}

فكر بعناية في الأخطاء التي وقعت فيها، مع الرجوع إلى الاستجابات في سجل الاستجابات. ثم حاول تصحيح الحل، مع إنتاج رد لاحق يتضمن حلًا يتم تنفيذه وتقييمه مرة أخرى. يمكنك استخدام أداة Python لتنفيذ الحسابات أثناء الرد على الحل إذا لزم الأمر.

تأكد من وضع إجابتك النهائية، والتي يجب أن تكون رقمًا وحيدًا، داخل كتلة \\boxed{{answer}} مع الحل الكامل (في خطوة الإجابة النهائية).

"""

JUDGE_PROMPT_AR = """
أنت حكم. مهمتك هي تقييم الحل المقدم لمشكلة من نوع {task_type}. هذه هي المشكلة التي عليك تقييم الحل المقدم لها:
{problem}

وهذه هي استجابة المرشح التي عليك تقييمها:
{candidate_response}

يرجى إنتاج نتيجة مع تسمية "الدرجة" (إذا كانت الاستجابة صحيحة، تكون الدرجة 1، وإلا فـ 0) مع توضيح السبب وراء حكمك على الحل المقدم للمشكلة.

"""

VERIFIER_PROMPT_AR = """
أنت مستخرج للإجابات. مهمتك هي استخراج الإجابة من الاستجابة لمشكلة من نوع {task_type}. هذه هي الاستجابة التي عليك استخراج الإجابة منها:
{response}

يرجى استخراج الإجابة، والتي يجب أن تكون رقمًا وحيدًا، من كتلة \\boxed{{answer}} الموجودة في الاستجابة.

"""

# --------- Helpers & Memory classes (kept behavior) ----------
def get_subject_from_config(config: str) -> str:
    """Extract subject from AR_XY config format"""
    if config.startswith('AR_'):
        subject_name = config[3:]  # Remove 'AR_' prefix
    else:
        subject_name = config
    
    # Map config names to subject categories
    subject_mapping = {
        'abstract_algebra': 'math',
        'college_mathematics': 'math',
        'elementary_mathematics': 'math',
        'high_school_mathematics': 'math',
        'high_school_statistics': 'math',
        'anatomy': 'biology',
        'college_biology': 'biology',
        'high_school_biology': 'biology',
        'clinical_knowledge': 'biology',
        'college_medicine': 'biology',
        'professional_medicine': 'biology',
        'medical_genetics': 'biology',
        'human_aging': 'biology',
        'human_sexuality': 'biology',
        'nutrition': 'biology',
        'virology': 'biology',
        'astronomy': 'physics',
        'college_physics': 'physics',
        'conceptual_physics': 'physics',
        'high_school_physics': 'physics',
        'college_chemistry': 'chemistry',
        'high_school_chemistry': 'chemistry',
        'high_school_european_history': 'history',
        'high_school_us_history': 'history',
        'high_school_world_history': 'history',
        'prehistory': 'history',
        'high_school_geography': 'geography',
        'business_ethics': 'economics',
        'econometrics': 'economics',
        'high_school_macroeconomics': 'economics',
        'high_school_microeconomics': 'economics',
        'management': 'economics',
        'marketing': 'economics',
        'professional_accounting': 'economics',
        'high_school_government_and_politics': 'political_science',
        'international_law': 'political_science',
        'jurisprudence': 'political_science',
        'professional_law': 'political_science',
        'public_relations': 'political_science',
        'security_studies': 'political_science',
        'us_foreign_policy': 'political_science',
        'world_religions': 'islamic_studies'
    }
    
    return subject_mapping.get(subject_name, 'general')


def get_subject_specific_roles(subject: str, m: int) -> List[str]:
    if subject in SUBJECT_ROLES:
        roles = SUBJECT_ROLES[subject][:m]
        while len(roles) < m:
            roles.append(f"خبير عام {len(roles)+1}")
        return roles
    else:
        return [f"خبير {i+1}" for i in range(m)]


def extract_roles(planner_response: str, m: int, subject: str = 'general') -> List[str]:
    roles = []
    roles_section = re.search(r"الأدوار المؤثرة:\s*(.+?)(?:\n[أ-ي][أ-ي ]+?:|\Z)", planner_response, flags=re.S | re.I)
    if not roles_section:
        roles_section = re.search(r"Influential Roles:\s*(.+?)(?:\n[A-Z][a-zA-Z ]+?:|\Z)", planner_response, flags=re.S | re.I)
    if roles_section:
        roles_text = roles_section.group(1).strip()
        numbered_roles = re.findall(r"\d+\.\s*([^:]+):", roles_text)
        if numbered_roles:
            roles.extend([r.strip() for r in numbered_roles])
    seen = set()
    roles = [r for r in roles if not (r in seen or seen.add(r))]
    if len(roles) < m:
        subject_roles = get_subject_specific_roles(subject, m - len(roles))
        roles.extend(subject_roles)
    return roles[:m]


def parse_score(score_str: str) -> float:
    match = re.search(r"الدرجة:\s*([01])", score_str, flags=re.I)
    if not match:
        match = re.search(r"Score:\s*([01])", score_str, flags=re.I)
    if match:
        return int(match.group(1))
    return 0


class EpisodicMemory:
    def __init__(self, memory_file=None):
        self.memory = []
        self.tokenized_corpus = []
        self.bm25 = None
        self.memory_file = memory_file
        if memory_file:
            self.load_memory_safe(memory_file)

    def load_memory_safe(self, filepath: str):
        if os.path.exists(filepath) and os.stat(filepath).st_size > 0:
            try:
                self.load_memory(filepath)
            except json.JSONDecodeError as e:
                print(f"Warning: Could not load episodic memory from {filepath} due to JSON error: {e}. Starting empty.")
                self.memory = []
                self.tokenized_corpus = []
                self.bm25 = None
            except Exception as e:
                print(f"Warning: Error loading episodic memory from {filepath}: {e}. Starting empty.")
                self.memory = []
                self.tokenized_corpus = []
                self.bm25 = None
        else:
            self.memory = []
            self.tokenized_corpus = []
            self.bm25 = None

    def load_memory(self, filepath: str):
        with open(filepath, 'r', encoding='utf-8') as f:
            self.memory = json.load(f)
        self.tokenized_corpus = [word_tokenize(entry['problem'].lower()) for entry in self.memory if entry.get('problem')]
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        else:
            self.bm25 = None

    def retrieve(self, query: str, k=5) -> List[Dict[str, str]]:
        if not self.bm25:
            return []
        tokenized_query = word_tokenize(query.lower())
        scores = self.bm25.get_scores(tokenized_query)
        top_n = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            {"problem": self.memory[i].get("problem", ""), "solution": self.memory[i].get("solution", "")}
            for i in top_n if self.memory[i].get('solution')
        ]

    def update(self, problem: str, answer: str):
        if not problem or not answer:
            return
        self.memory.append({'problem': problem, 'solution': answer})
        self.tokenized_corpus = [word_tokenize(entry['problem'].lower()) for entry in self.memory if entry.get('problem')]
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        else:
            self.bm25 = None

    def save_memory(self, filepath: str):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.memory, f, indent=2, ensure_ascii=False)


class SharedMemory:
    def __init__(self, m: int):
        self.memory = []
        self.m = m

    def update(self, new_entries: List[Dict]):
        self.memory.extend(new_entries)
        self.memory = sorted(self.memory, key=lambda x: x["score"], reverse=True)[:self.m]


def format_question(question_data: Dict[str, Any]) -> str:

    """Format question for MMMLU dataset structure"""
    question = question_data.get('Question', '')
    formatted = question
    for choice in ['A', 'B', 'C', 'D']:
        if choice in question_data:
            formatted += f"\n{choice}. {question_data[choice]}"
    
    return formatted


def extract_answer_from_response(response: str) -> str:
    boxed_match = re.search(r"\\boxed\{([ABCD])\}", response, re.I)
    if boxed_match:
        return boxed_match.group(1).upper()
    patterns = [
        r"الإجابة الصحيحة هي\s*([ABCD])",
        r"الإجابة\s*هي\s*([ABCD])",
        r"الجواب\s*([ABCD])",
        r"Answer is\s*([ABCD])",
        r"Answer:\s*([ABCD])",
        r"الإجابة:\s*([ABCD])"
    ]
    for pattern in patterns:
        match = re.search(pattern, response, re.I)
        if match:
            return match.group(1).upper()
    match = re.search(r"\b([ABCD])\b(?!.*\b[ABCD]\b)", response, re.I)
    if match:
        return match.group(1).upper()
    return "A"

import random as _random_module

def exponential_backoff(attempt: int, base_delay: float = 1.0, max_delay: float = 60.0) -> float:
    delay = min(base_delay * (2 ** attempt), max_delay)
    jitter = _random_module.uniform(0.1, 0.3) * delay
    return delay + jitter


# We'll set up global clients at module import time to be shared by threads.
# The user must set environment variables for keys/endpoints as before.
try:
    import openai
    client = openai.AzureOpenAI(
        api_key=os.environ.get("AZURE_OPENAI_KEY", ""),
        azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", ""),
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", ""),
    )
    fanar_client = openai.OpenAI(
        base_url=os.environ.get('FANAR_END_POINT', ''),
        api_key=os.environ.get('FANAR_API_KEY', '')
    )
except Exception as e:
    # If import fails, we'll catch at runtime when trying to call LLMs.
    client = None
    fanar_client = None
    logger.debug("openai package not fully initialized at module import: %s", e)


def call_fanar_with_retry(messages: List[Dict[str, str]], model="gemma3-27b-sft", temperature=0.2, max_retries=3):
    if fanar_client is None:
        raise RuntimeError("Fanar client not initialized. Set FANAR env vars and ensure openai package is available.")
    for attempt in range(max_retries + 1):
        try:
            response = fanar_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                extra_body={"chat_template_kwargs": {"no_thinking": True}}
            )
            return response.choices[0].message.content
        except Exception as e:
            # Use broad handling similar to original wrappers (we can't import exact exception classes reliably)
            if attempt == max_retries:
                logger.error(f"Fanar call failed after {max_retries} retries: {e}")
                raise
            delay = exponential_backoff(attempt)
            logger.warning(f"Fanar error, retrying in {delay:.2f}s: {e}")
            time.sleep(delay)
            

def call_openai_with_retry(messages: List[Dict[str, str]], model="gpt-5-chat", temperature=0.2, max_retries=3):
    if client is None:
        raise RuntimeError("OpenAI/AzureOpenAI client not initialized. Set AZURE env vars and ensure openai package is available.")
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
            return response.choices[0].message.content
        except Exception as e:
            if attempt == max_retries:
                logger.error(f"OpenAI call failed after {max_retries} retries: {e}")
                raise
            delay = exponential_backoff(attempt)
            logger.warning(f"OpenAI error, retrying in {delay:.2f}s: {e}")
            time.sleep(delay)

# We'll set a proxy function `call_llm` at runtime inside process_config depending on args.model.

# --------- Argument parsing ----------
def parse_args():
    parser = argparse.ArgumentParser(description="Arabic MMMLU Multi-Config Runner")
    parser.add_argument("--model", type=str, default="fanar", choices=["fanar", "openai"],
                        help="Model to use (fanar or openai)")
    parser.add_argument("--config", type=str, default="abstract_algebra",
                        help="Single config to run (ignored if --all-configs is set)")
    parser.add_argument("--all-configs", action="store_true", help="Run through all Arabic MMMLU configs")
    parser.add_argument("--num_test", type=int, default=None, help="Number of test cases to run (default: all)")
    parser.add_argument("--agents", type=int, default=2, help="Number of agents")
    parser.add_argument("--rounds", type=int, default=2, help="Number of reasoning rounds")
    parser.add_argument("--output_dir", type=str, default="content", help="Output directory for results")
    parser.add_argument("--memory_file", type=str, default=None, help="Path to episodic memory file (per-config default used if not set)")
    parser.add_argument("--parallel", action="store_true", help="Parallelize across categories (off by default)")
    parser.add_argument("--max-workers", type=int, default=4, help="Max parallel workers when --parallel is set")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logs (planner/agent/judge/verifier traces)")
    return parser.parse_args()


# --------- The per-config processing function ----------
def process_config(config: str, args) -> Dict[str, Any]:
    """
    Process one config (load dataset, iterate problems, run multi-agent flow).
    Returns stats dict for the config; also writes files into output_dir/<config>/.
    """
    # Select LLM wrapper
    call_llm = call_openai_with_retry if args.model == "openai" else call_fanar_with_retry

    print(f"Starting config: {config}")

    config_output = os.path.join(args.output_dir, config)
    os.makedirs(config_output, exist_ok=True)

    # Setup per-config verbose logger/handler if requested
    cfg_logger = logging.getLogger(f"{__name__}.{config}")
    handler_added = False
    verbose_handler = None
    if args.verbose:
        cfg_logger.setLevel(logging.DEBUG)
        verbose_log_file = os.path.join(config_output, "verbose.log")
        verbose_handler = logging.FileHandler(verbose_log_file, encoding="utf-8")
        verbose_handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        verbose_handler.setFormatter(formatter)
        if not any(isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", "") == verbose_log_file
                   for h in cfg_logger.handlers):
            cfg_logger.addHandler(verbose_handler)
            handler_added = True
        cfg_logger.propagate = False
        cfg_logger.debug("=" * 100)
        cfg_logger.debug("VERBOSE LOGGING ENABLED FOR CONFIG: %s", config)
        cfg_logger.debug("Log file: %s", verbose_log_file)
        cfg_logger.debug("=" * 100)
    else:
        cfg_logger.setLevel(logger.level)

    memory_file = args.memory_file or os.path.join(config_output, f"{config}_mmmlu_memory.json")
    episodic_memory = EpisodicMemory(memory_file=memory_file)

    try:
        dataset = load_dataset("openai/MMMLU", 'AR_XY', split="test")
        category = config
        if category:
            dataset = dataset.filter(lambda x: x['Subject'] == category)
            print(f"Loaded dataset for config '{config}' with {len(dataset)} problems.")
        else:
            print(f"Loaded dataset for config '{config}' with {len(dataset)} problems (no category filtering).")
    except Exception as e:
        logger.error(f"[{config}] Failed to load openai/MMMLU config={config}: {e}")
        if handler_added and verbose_handler:
            cfg_logger.removeHandler(verbose_handler)
        return {"total_problems": 0, "correct": 0, "accuracy": 0.0, "error": str(e)}

    questions = list(dataset)
    if args.num_test:
        questions = questions[:args.num_test]
    random.shuffle(questions)

    all_responses = []
    correct_count = 0

    use_tqdm = not args.parallel

    if use_tqdm:
        main_iter = enumerate(tqdm(questions, desc=f"Solving ({config})", unit="problem"))
    else:
        main_iter = enumerate(questions)

    total = len(questions)
    for problem_idx, data in main_iter:
        formatted_problem = format_question(data)
        
        if args.verbose:
            cfg_logger.debug("\n" + "=" * 100)
            cfg_logger.debug("PROBLEM %d/%d - STARTING", problem_idx + 1, total)
            cfg_logger.debug("=" * 100)
            cfg_logger.debug("\n[FORMATTED PROBLEM]\n%s", formatted_problem)
            cfg_logger.debug("\n" + "-" * 100)
            cfg_logger.debug("[GROUND TRUTH DATA]")
            cfg_logger.debug("-" * 100)
            cfg_logger.debug("%s", json.dumps(data, ensure_ascii=False, indent=2))
            cfg_logger.debug("-" * 100)
        
        correct_answer = data['Answer']
        if isinstance(correct_answer, int):
            correct_answer = chr(ord('A') + correct_answer)
        else:
            correct_answer = str(correct_answer).upper()
        
        task_type = "الأسئلة متعددة الخيارات"
        shared_memory = SharedMemory(args.agents)

        try:
            # Planner
            subject = get_subject_from_config(config)
            concrete_task_type = f"{task_type} في مجال {subject}"
            planner_prompt = PLANNER_PROMPT_AR.format(
                task_type=concrete_task_type, 
                problem=formatted_problem, 
                m=args.agents, 
                subject=subject
            )
            
            if args.verbose:
                cfg_logger.debug("\n" + "=" * 100)
                cfg_logger.debug("STEP 1: PLANNER - Problem %d/%d", problem_idx + 1, total)
                cfg_logger.debug("=" * 100)
                cfg_logger.debug("\n[PLANNER PROMPT]\n%s", planner_prompt)
                cfg_logger.debug("\n" + "-" * 100)
                cfg_logger.debug("[CALLING PLANNER LLM...]")
                cfg_logger.debug("-" * 100)
            
            planner_context = [{"role": "user", "content": planner_prompt}]
            planner_response = call_llm(planner_context)

            if args.verbose:
                cfg_logger.debug("\n[PLANNER RESPONSE]\n%s", planner_response)
                cfg_logger.debug("-" * 100)

            roles = extract_roles(planner_response, args.agents, subject)
            if len(roles) < args.agents:
                roles = get_subject_specific_roles(subject, args.agents)

            if args.verbose:
                cfg_logger.debug("\n[EXTRACTED ROLES]")
                for i, role in enumerate(roles, 1):
                    cfg_logger.debug("  Role %d: %s", i, role)
                cfg_logger.debug("-" * 100)

            agent_responses = [""] * args.agents
            judge_responses = [""] * args.agents

            external_retrieval = episodic_memory.retrieve(formatted_problem)

            # Rounds
            for iteration in range(args.rounds):
                if args.verbose:
                    cfg_logger.debug("\n" + "=" * 100)
                    cfg_logger.debug("STEP 2: REASONING ROUND %d/%d - Problem %d/%d", 
                                   iteration + 1, args.rounds, problem_idx + 1, total)
                    cfg_logger.debug("=" * 100)
                
                # Build response_store
                response_store_text = "\n".join(
                    f"الخبير: {entry['agent']}\nالرد: {entry['response']}\nالدرجة: {entry['score']}\n"
                    for entry in shared_memory.memory
                ) or "لا يوجد"

                if args.verbose:
                    cfg_logger.debug("\n[RESPONSE STORE - Current State]")
                    cfg_logger.debug("%s", response_store_text)
                    cfg_logger.debug("-" * 100)

                for i, role in enumerate(roles):
                    prev_response = agent_responses[i]

                    if external_retrieval:
                        external_retrieval_text = "\n\n".join(
                            f"المسألة:\n{entry['problem']}\n\nالرد:\n{entry['solution']}"
                            for entry in external_retrieval
                        )
                        self_retrieval_text = "لا يوجد"
                    else:
                        external_retrieval_text = "لا يوجد"
                        self_retrieval_text = "لا يوجد"

                    dynamic_prompt = DYNAMIC_AGENT_PROMPT_AR.format(
                        role=role,
                        task_type=concrete_task_type,
                        problem=formatted_problem,
                        external_retrieval=external_retrieval_text,
                        self_retrieval=self_retrieval_text,
                        prev_response=prev_response if prev_response else "لا يوجد",
                        response_store=response_store_text
                    )

                    if args.verbose:
                        cfg_logger.debug("\n" + "-" * 100)
                        cfg_logger.debug("AGENT %d/%d: %s (Round %d/%d)", 
                                       i + 1, args.agents, role, iteration + 1, args.rounds)
                        cfg_logger.debug("-" * 100)
                        cfg_logger.debug("\n[AGENT PROMPT]\n%s", dynamic_prompt)
                        cfg_logger.debug("\n" + "·" * 100)
                        cfg_logger.debug("[CALLING AGENT LLM...]")
                        cfg_logger.debug("·" * 100)

                    # Call agent
                    response = call_llm([{"role": "user", "content": dynamic_prompt}])
                    
                    if args.verbose:
                        cfg_logger.debug("\n[AGENT RESPONSE]\n%s", response)
                        cfg_logger.debug("·" * 100)

                    # Judge evaluation
                    judge_prompt = JUDGE_PROMPT_AR.format(
                        task_type=concrete_task_type, 
                        problem=formatted_problem, 
                        candidate_response=response
                    )
                    
                    if args.verbose:
                        cfg_logger.debug("\n[JUDGE PROMPT]\n%s", judge_prompt)
                        cfg_logger.debug("\n" + "·" * 100)
                        cfg_logger.debug("[CALLING JUDGE LLM...]")
                        cfg_logger.debug("·" * 100)
                    
                    score_str = call_llm([{"role": "user", "content": judge_prompt}])
                    score = parse_score(score_str)

                    if args.verbose:
                        cfg_logger.debug("\n[JUDGE RESPONSE]\n%s", score_str)
                        cfg_logger.debug("\n[PARSED SCORE]: %s", score)
                        cfg_logger.debug("·" * 100)

                    agent_responses[i] = response
                    judge_responses[i] = score_str

                    shared_memory.update([{
                        "agent": role,
                        "response": response,
                        "score": score
                    }])

            # Selection and verification
            if args.verbose:
                cfg_logger.debug("\n" + "=" * 100)
                cfg_logger.debug("STEP 3: FINAL SELECTION & VERIFICATION - Problem %d/%d", 
                               problem_idx + 1, total)
                cfg_logger.debug("=" * 100)
            
            if shared_memory.memory:
                best_entry = max(shared_memory.memory, key=lambda x: x["score"])
                best_response = best_entry["response"]
                best_agent = best_entry.get("agent", "unknown")
                best_score = best_entry.get("score", None)
            else:
                best_response = agent_responses[0] if agent_responses else ""
                best_agent = roles[0] if roles else "unknown"
                best_score = None

            if args.verbose:
                cfg_logger.debug("\n[BEST RESPONSE SELECTED]")
                cfg_logger.debug("Agent: %s", best_agent)
                cfg_logger.debug("Score: %s", best_score)
                cfg_logger.debug("\n[BEST RESPONSE CONTENT]\n%s", best_response)
                cfg_logger.debug("-" * 100)

            verifier_prompt = VERIFIER_PROMPT_AR.format(
                task_type=concrete_task_type, 
                response=best_response
            )
            
            if args.verbose:
                cfg_logger.debug("\n[VERIFIER PROMPT]\n%s", verifier_prompt)
                cfg_logger.debug("\n" + "-" * 100)
                cfg_logger.debug("[CALLING VERIFIER LLM...]")
                cfg_logger.debug("-" * 100)
            
            verifier_response = call_llm([{"role": "user", "content": verifier_prompt}])
            final_answer = extract_answer_from_response(verifier_response)

            if args.verbose:
                cfg_logger.debug("\n[VERIFIER RESPONSE]\n%s", verifier_response)
                cfg_logger.debug("\n[EXTRACTED FINAL ANSWER]: %s", final_answer)
                cfg_logger.debug("-" * 100)

            episodic_memory.update(formatted_problem, best_response)
            episodic_memory.save_memory(memory_file)

            is_correct = 1 if final_answer == correct_answer else 0
            if is_correct:
                correct_count += 1

            if args.verbose:
                cfg_logger.debug("\n" + "=" * 100)
                cfg_logger.debug("PROBLEM %d/%d - FINAL RESULT", problem_idx + 1, total)
                cfg_logger.debug("=" * 100)
                cfg_logger.debug("Final Answer:    %s", final_answer)
                cfg_logger.debug("Ground Truth:    %s", correct_answer)
                cfg_logger.debug("Is Correct:      %s", "✓ YES" if is_correct else "✗ NO")
                cfg_logger.debug("Running Correct: %d/%d (%.2f%%)", 
                               correct_count, problem_idx + 1, 
                               (correct_count / (problem_idx + 1)) * 100)
                cfg_logger.debug("=" * 100 + "\n")

            all_responses.append({
                "problem": formatted_problem,
                "subject": data.get("Subject", config),
                "planner_response": planner_response,
                "dynamic_agent_responses(upon convergence)": agent_responses,
                "judge_responses(upon convergence)": judge_responses,
                "shared_memory": shared_memory.memory,
                "final_answer": final_answer,
                "ground_truth": correct_answer,
                "is_correct": is_correct
            })

        except Exception as e:
            logger.error(f"[{config}] Error processing problem {problem_idx + 1}/{total}: {e}")
            all_responses.append({
                "problem": formatted_problem,
                "subject": data.get("Subject", config),
                "planner_response": f"ERROR: {str(e)}",
                "final_answer": "ERROR",
                "ground_truth": correct_answer,
                "is_correct": 0,
                "error": str(e)
            })
            if args.verbose:
                cfg_logger.debug("\n" + "!" * 100)
                cfg_logger.debug("ERROR - Problem %d/%d", problem_idx + 1, total)
                cfg_logger.debug("!" * 100)
                cfg_logger.exception("Exception details: %s", e)
                cfg_logger.debug("!" * 100 + "\n")

        # Periodic progress print when running parallel 
        if args.parallel and (problem_idx + 1) % 10 == 0:
            print(f"[{config}] processed {problem_idx + 1}/{total} problems (correct so far: {correct_count})")

    # End of problems for this config
    accuracy = sum(1 for resp in all_responses if resp.get("is_correct") == 1) / len(all_responses) if all_responses else 0.0

    # Save outputs
    results_file = os.path.join(config_output, f"{config}_mmmlu_responses.pkl")
    with open(results_file, "wb") as f:
        pickle.dump(all_responses, f)

    stats = {
        "total_problems": len(all_responses),
        "correct": correct_count,
        "accuracy": accuracy,
        "model": args.model,
        "agents": args.agents,
        "rounds": args.rounds
    }
    stats_file = os.path.join(config_output, f"{config}_mmmlu_stats.json")
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"Finished config: {config} -> total={len(all_responses)}, correct={correct_count}, accuracy={accuracy*100:.2f}%")

    if args.verbose:
        cfg_logger.debug("\n" + "=" * 100)
        cfg_logger.debug("CONFIG COMPLETED: %s", config)
        cfg_logger.debug("Total Problems: %d", len(all_responses))
        cfg_logger.debug("Correct: %d", correct_count)
        cfg_logger.debug("Accuracy: %.2f%%", accuracy * 100)
        cfg_logger.debug("=" * 100)

    # clean up handler
    if handler_added and verbose_handler:
        cfg_logger.removeHandler(verbose_handler)
        cfg_logger.propagate = True

    return stats


# --------- Main ----------
def main():
    args = parse_args()
    # set global verbosity
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    else:
        logger.setLevel(logging.INFO)

    print("=" * 80)
    print("Xolver: Arabic MMMLU Multi-Config Runner")
    print(f"Model: {args.model}  Agents: {args.agents}  Rounds: {args.rounds}")
    print(f"Output dir: {args.output_dir}  Parallel: {args.parallel}  Max workers: {args.max_workers}  Verbose: {args.verbose}")
    print("=" * 80)

    os.makedirs(args.output_dir, exist_ok=True)

    configs_to_run = ALL_MMMLU_AR_CONFIGS if args.all_configs else [args.config]

    per_config_stats = {}

    if args.parallel:
        # Use ThreadPoolExecutor for IO-bound LLM calls. Threads share global clients created above.
        max_workers = max(1, args.max_workers)
        print(f"Running {len(configs_to_run)} configs in parallel with up to {max_workers} workers...")
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            future_to_cfg = {ex.submit(process_config, cfg, args): cfg for cfg in configs_to_run}
            for fut in as_completed(future_to_cfg):
                cfg = future_to_cfg[fut]
                try:
                    stats = fut.result()
                except Exception as e:
                    logger.error(f"Config {cfg} failed in parallel execution: {e}")
                    stats = {"total_problems": 0, "correct": 0, "accuracy": 0.0, "error": str(e)}
                per_config_stats[cfg] = stats
                print(f"[{cfg}] DONE -> {stats.get('total_problems',0)} problems, correct={stats.get('correct',0)}, acc={stats.get('accuracy',0):.2f}")
    else:
        # Sequential run (safer, recommended if you worry about rate limits)
        print(f"Running {len(configs_to_run)} configs sequentially...")
        for idx, cfg in enumerate(configs_to_run, start=1):
            print(f"\n[{idx}/{len(configs_to_run)}] Starting config: {cfg}")
            stats = process_config(cfg, args)
            per_config_stats[cfg] = stats

    # Save global summary
    global_summary = os.path.join(args.output_dir, "global_summary_stats.json")
    with open(global_summary, "w", encoding="utf-8") as f:
        json.dump(per_config_stats, f, indent=2, ensure_ascii=False)

    print("\n=== SUMMARY ACROSS CONFIGS ===")
    for cfg, s in per_config_stats.items():
        t = s.get("total_problems", s.get("total_problems", 0))
        c = s.get("correct", 0)
        a = s.get("accuracy", 0.0)
        err = s.get("error", None)
        if err:
            print(f"{cfg}: ERROR -> {err}")
        else:
            print(f"{cfg}: total={t}, correct={c}, accuracy={a:.2f}")
    print(f"Global summary saved to {global_summary}")


if __name__ == "__main__":
    main()