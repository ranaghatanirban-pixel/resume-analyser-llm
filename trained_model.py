from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

# ── Constants ──────────────────────────────────────────────────────────────────
BASE_MODEL = os.getenv("BASE_MODEL", "google/gemma-2b-it")
DEFAULT_HF_ADAPTER = "riju12/resume-analyser-gemma-lora"
LOCAL_ADAPTER_DIR = Path(__file__).resolve().parent / "gemma-resume-analyser"

# Default to "local" for local Mac execution; set INFERENCE_MODE=api for HF API.
INFERENCE_MODE = os.getenv("INFERENCE_MODE", "local").lower()

REQUIRED_SECTIONS = [
    "Candidate Name",
    "Target Field",
    "Education",
    "Experience",
    "Skills",
    "Strengths",
    "Missing Skills",
    "Job Fit Score",
]

SECTION_ALIASES = {
    "candidate name": "Candidate Name",
    "candidate": "Candidate Name",
    "name": "Candidate Name",
    "target field": "Target Field",
    "target fields": "Target Field",
    "target role": "Target Field",
    "education": "Education",
    "experience": "Experience",
    "work experience": "Experience",
    "skills": "Skills",
    "technical skills": "Skills",
    "strengths": "Strengths",
    "missing skills": "Missing Skills",
    "job fit score": "Job Fit Score",
    "job-fit score": "Job Fit Score",
    "fit score": "Job Fit Score",
}

_SORTED_ALIASES = sorted(SECTION_ALIASES.keys(), key=len, reverse=True)
_alias_group = "(" + "|".join(re.escape(a) for a in _SORTED_ALIASES) + ")"
# Use [*]{0,2} instead of \*{0,2} — the latter is rejected by Python 3.14+
_HEADING_PATTERN = re.compile(
    r"(?im)^(?:\s*(?:\d+[.)]\s*|[-*•]\s*|#+\s*)?)?[*]{0,2}"
    + _alias_group
    + r"[*]{0,2}\s*:\s*[*]{0,2}(.*)$"
)
_INLINE_HEADING_PATTERN = re.compile(
    r"(?i)(?<!\w)" + _alias_group + r"\s*:"
)

_MODEL_CACHE: tuple[Any, Any, str] | None = None


# ── Token helper ───────────────────────────────────────────────────────────────
def get_hf_token() -> str | None:
    """Return a Hugging Face token from session state, env, Streamlit secrets, or hf cache."""
    try:
        import streamlit as st  # noqa: PLC0415

        override = st.session_state.get("hf_token_override")
        if override and str(override).strip():
            return str(override).strip()
    except Exception:
        pass

    for env_key in ("HF_TOKEN", "HF_token", "hf_token", "HUGGING_FACE_HUB_TOKEN"):
        token = os.getenv(env_key)
        if token and token.strip():
            return token.strip()
    try:
        import streamlit as st  # noqa: PLC0415
        for secret_key in ("HF_TOKEN", "HF_token", "hf_token"):
            secret_token = st.secrets.get(secret_key)
            if secret_token and str(secret_token).strip():
                return str(secret_token).strip()
    except Exception:
        pass
    try:
        from huggingface_hub import HfFolder  # noqa: PLC0415
        cached = HfFolder.get_token()
        if cached and cached.strip():
            return cached.strip()
    except Exception:
        pass
    return None


# ── Prompt builder ─────────────────────────────────────────────────────────────
def build_prompt_text(resume_text: str) -> str:
    """Build the structured analysis prompt (plain text, no tokenizer needed)."""
    return (
        "Analyze the resume below and return a structured professional assessment.\n"
        "Use EXACTLY these 8 headings, each once, in this order:\n"
        "Candidate Name:\n"
        "Target Field:\n"
        "Education:\n"
        "Experience:\n"
        "Skills:\n"
        "Strengths:\n"
        "Missing Skills:\n"
        "Job Fit Score:\n\n"
        "Rules:\n"
        "- Write the value on the same line or directly below each heading.\n"
        '- If information is unavailable, write "Not mentioned".\n'
        "- Job Fit Score must be an integer out of 100, e.g. 85/100.\n"
        "- Keep each section concise and in plain text (no markdown).\n\n"
        f"Resume:\n{resume_text}\n\nAnswer:\n"
    )


# ── HF Inference API mode (default for cloud) ──────────────────────────────────
def _analyze_via_api(resume_text: str, hf_token: str) -> str:
    """Call the HuggingFace Inference API — no local GPU or large RAM needed."""
    from huggingface_hub import InferenceClient  # noqa: PLC0415

    client = InferenceClient(token=hf_token)
    prompt = build_prompt_text(resume_text)

    try:
        response = client.text_generation(
            prompt,
            model=BASE_MODEL,
            max_new_tokens=512,
            do_sample=False,
            repetition_penalty=1.05,
            return_full_text=False,
        )
    except Exception as text_gen_exc:
        err_msg = str(text_gen_exc)
        if any(k in err_msg for k in ("401", "403", "GatedRepoError", "Invalid user token", "gated")):
            raise EnvironmentError(
                f"GatedRepoError: Hugging Face authentication failed for {BASE_MODEL}. "
                f"Ensure your HF_TOKEN is valid and you accepted the Gemma licence. "
                f"Original error: {err_msg}"
            ) from text_gen_exc
        chat_resp = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            model=BASE_MODEL,
            max_tokens=512,
        )
        response = chat_resp.choices[0].message.content or ""

    return format_analysis(response)


# ── Local model mode (for local dev with GPU or large RAM) ─────────────────────
def detect_device() -> str:
    import torch  # noqa: PLC0415
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_from_hf_with_fallback(loader: Any, model_id: str, **kwargs: Any) -> Any:
    offline_kwargs = dict(kwargs, local_files_only=True)
    try:
        return loader.from_pretrained(model_id, **offline_kwargs)
    except OSError:
        return loader.from_pretrained(model_id, **kwargs)


def load_model_and_tokenizer() -> tuple[Any, Any, str]:
    """Load and cache the Gemma model + LoRA adapter locally."""
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    device = detect_device()
    print(f"[Gemma] Loading on device: {device}", flush=True)

    adapter_path = (
        str(LOCAL_ADAPTER_DIR)
        if (LOCAL_ADAPTER_DIR / "adapter_config.json").is_file()
        else DEFAULT_HF_ADAPTER
    )
    hf_token = get_hf_token()
    if not hf_token:
        raise EnvironmentError(
            "GatedRepoError: HF_TOKEN is required for local model loading. "
            "Set HF_TOKEN in your secrets or use INFERENCE_MODE=api."
        )
    auth = {"token": hf_token}

    try:
        print("[Gemma] Loading tokenizer...", flush=True)
        tokenizer = _load_from_hf_with_fallback(AutoTokenizer, BASE_MODEL, **auth)
    except Exception as exc:
        raise EnvironmentError(f"GatedRepoError: {exc}") from exc

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
    model_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "low_cpu_mem_usage": True,
        **auth,
    }
    if device == "cuda":
        model_kwargs["device_map"] = "auto"
    elif device == "mps":
        model_kwargs["device_map"] = {"": "mps"}

    try:
        print("[Gemma] Loading base model weights...", flush=True)
        base_model = _load_from_hf_with_fallback(AutoModelForCausalLM, BASE_MODEL, **model_kwargs)
    except Exception as exc:
        raise EnvironmentError(f"GatedRepoError: {exc}") from exc

    print(f"[Gemma] Attaching LoRA adapter from {adapter_path}...", flush=True)
    is_local = Path(adapter_path).exists()
    model = PeftModel.from_pretrained(base_model, adapter_path, **({} if is_local else auth))
    if device == "cpu":
        model = model.to(device)
    model.eval()

    print("[Gemma] Model ready!", flush=True)
    _MODEL_CACHE = (model, tokenizer, device)
    return _MODEL_CACHE


def _analyze_local(resume_text: str) -> str:
    """Run the fine-tuned Gemma + LoRA model locally."""
    import torch  # noqa: PLC0415

    model, tokenizer, device = load_model_and_tokenizer()

    user_content = build_prompt_text(resume_text)
    messages = [{"role": "user", "content": user_content}]
    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = user_content

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    target_device = model.device if device == "cuda" else device
    inputs = {k: v.to(target_device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    input_length = inputs["input_ids"].shape[1]
    raw_output = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    return format_analysis(raw_output)


# ── RAM & environment checks ──────────────────────────────────────────────────
def get_total_ram_gb() -> float | None:
    """Return effective RAM limit in GiB (respecting container cgroups), or None."""
    limits: list[float] = []

    # Check Linux cgroup v2 & v1 limits first (Docker / Kubernetes / Streamlit Cloud)
    for cgroup_path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        if cgroup_path.is_file():
            try:
                raw = cgroup_path.read_text(encoding="utf-8").strip()
                if raw != "max":
                    val = int(raw)
                    # Ignore sentinel unlimited values (>= 1 TiB)
                    if 0 < val < 1024**4:
                        limits.append(val / (1024**3))
            except Exception:
                pass

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    limits.append(kb / (1024 * 1024))
                    break
        except Exception:
            pass

    if not limits:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                limits.append((pages * page_size) / (1024**3))
        except Exception:
            pass

    return min(limits) if limits else None


def can_run_local_model(min_ram_gb: float = 8.0) -> bool:
    """Return True only when local mode is selected AND host has enough RAM for Gemma 2B."""
    if INFERENCE_MODE != "local":
        return False
    # Never load 5-10 GB Gemma weights on Streamlit Community Cloud (/mount/src)
    if Path("/mount/src").exists():
        return False
    ram_gb = get_total_ram_gb()
    if ram_gb is not None and ram_gb < min_ram_gb:
        return False
    return True


_SKILL_CATALOG = [
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Go", "Rust", "SQL",
    "R", "Scala", "HTML", "CSS", "React", "Next.js", "Node.js", "Django", "Flask",
    "FastAPI", "Spring Boot", "PyTorch", "TensorFlow", "Scikit-learn", "Pandas",
    "NumPy", "XGBoost", "Transformers", "LangChain", "NLP", "Machine Learning",
    "Deep Learning", "Data Analysis", "Power BI", "Tableau", "Excel", "Spark",
    "AWS", "GCP", "Azure", "Docker", "Kubernetes", "Git", "CI/CD", "Linux",
    "PostgreSQL", "MongoDB", "Redis", "Selenium", "Streamlit", "Figma",
]

_FIELD_KEYWORDS = {
    "AI / ML Engineering": ("pytorch", "tensorflow", "machine learning", "deep learning", "nlp", "transformers", "xgboost", "scikit-learn"),
    "Data Analytics / Science": ("pandas", "numpy", "power bi", "tableau", "excel", "data analysis", "sql", "statistics"),
    "Full-Stack / Web Development": ("react", "next.js", "node.js", "django", "flask", "fastapi", "javascript", "typescript", "html", "css"),
    "Cloud & DevOps": ("aws", "gcp", "azure", "docker", "kubernetes", "ci/cd", "terraform", "linux"),
    "Finance & Accounting": ("finance", "accounting", "financial", "audit", "valuation", "tax", "bloomberg"),
    "Human Resources": ("recruitment", "talent acquisition", "hr", "onboarding", "payroll", "employee"),
    "Marketing & Growth": ("seo", "sem", "marketing", "campaign", "google analytics", "content", "social media"),
}


def _analyze_lightweight(resume_text: str) -> str:
    """Fast, zero-OOM structured extraction fallback for low-RAM cloud containers."""
    lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]
    lowered = resume_text.lower()

    # Candidate Name: first short non-header line
    candidate_name = "Not mentioned"
    for ln in lines[:5]:
        if len(ln.split()) <= 5 and "@" not in ln and not any(
            k in ln.lower() for k in ("resume", "curriculum vitae", "cv", "phone", "email", "linkedin")
        ):
            candidate_name = ln
            break

    # Skills
    found_skills = [
        skill for skill in _SKILL_CATALOG
        if re.search(rf"(?<!\w){re.escape(skill.lower())}(?!\w)", lowered)
    ]

    # Target Field
    best_field = "Software / General"
    best_hits = 0
    for field, kws in _FIELD_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in lowered)
        if hits > best_hits:
            best_hits = hits
            best_field = field

    # Education & Experience lines
    edu_lines = [
        ln for ln in lines
        if any(k in ln.lower() for k in ("b.tech", "b.e", "b.sc", "m.tech", "m.sc", "mba", "bachelor", "master", "university", "college", "degree"))
    ]
    exp_lines = [
        ln for ln in lines
        if any(k in ln.lower() for k in ("intern", "engineer", "developer", "analyst", "manager", "experience", "worked", "consultant"))
    ]

    education = "; ".join(edu_lines[:2]) if edu_lines else "Not mentioned"
    experience = "; ".join(exp_lines[:2]) if exp_lines else "Not mentioned"
    skills_str = ", ".join(found_skills[:15]) if found_skills else "Not mentioned"

    # Missing skills tailored to target field
    field_kws = _FIELD_KEYWORDS.get(best_field, ("docker", "cloud", "git", "sql"))
    missing = [kw.title() for kw in field_kws if kw not in lowered][:5]
    missing_str = ", ".join(missing) if missing else "Cloud Deployment, System Design"

    strengths = (
        f"Demonstrated skills in {', '.join(found_skills[:5])}"
        if found_skills
        else "Clear resume structure"
    )

    score = min(92, 48 + len(found_skills) * 3 + (10 if edu_lines else 0) + (10 if exp_lines else 0))

    raw = (
        f"Candidate Name: {candidate_name}\n"
        f"Target Field: {best_field}\n"
        f"Education: {education}\n"
        f"Experience: {experience}\n"
        f"Skills: {skills_str}\n"
        f"Strengths: {strengths}\n"
        f"Missing Skills: {missing_str}\n"
        f"Job Fit Score: {score}/100"
    )
    return format_analysis(raw)


# ── Public entry-point ─────────────────────────────────────────────────────────
def analyze_resume(resume_text: str) -> str:
    """
    Analyse a resume:
    - If INFERENCE_MODE=local and host has >= 4 GiB RAM: run Gemma 2B + LoRA locally.
    - Otherwise (e.g. Streamlit Community Cloud 1 GiB RAM): try HF Inference API
      if HF_TOKEN is set, and fall back to lightweight extraction so the app
      never crashes with OOM.
    """
    hf_token = get_hf_token()

    if can_run_local_model():
        if not hf_token:
            raise EnvironmentError(
                "GatedRepoError: No HF_TOKEN found. "
                "Set HF_TOKEN in your secrets (or as an env var). "
                "Get a token at https://huggingface.co/settings/tokens and accept the "
                "Gemma licence at https://huggingface.co/google/gemma-2b-it"
            )
        return _analyze_local(resume_text)

    if hf_token:
        try:
            return _analyze_via_api(resume_text, hf_token)
        except Exception:
            pass

    return _analyze_lightweight(resume_text)


# ── Text normalization helpers ─────────────────────────────────────────────────
def detect_section(line: str) -> str | None:
    """Detect a canonical section heading from a single line of model output."""
    match = _HEADING_PATTERN.match(line.strip())
    if not match:
        return None
    alias = match.group(1).strip().lower()
    return SECTION_ALIASES.get(alias)


def format_analysis(result: str) -> str:
    """Normalize model output into 8 canonical sections without duplicates."""
    normalized = result.replace("\r\n", "\n").replace("\r", "\n").strip()

    lines_prepared: list[str] = []
    for raw_line in normalized.split("\n"):
        cleaned_line = raw_line.strip()
        if not cleaned_line:
            continue
        split_line = _INLINE_HEADING_PATTERN.sub(
            lambda m: f"\n{m.group(1)}:", cleaned_line
        )
        for sub_line in split_line.split("\n"):
            if sub_line.strip():
                lines_prepared.append(sub_line.strip())

    section_data: dict[str, list[str]] = {s: [] for s in REQUIRED_SECTIONS}
    current_section: str | None = None
    seen_sections: set[str] = set()

    for line in lines_prepared:
        match = _HEADING_PATTERN.match(line)
        if match:
            canonical = SECTION_ALIASES.get(match.group(1).strip().lower())
            if canonical is None:
                continue
            if canonical in seen_sections:
                current_section = None
                continue
            seen_sections.add(canonical)
            current_section = canonical
            inline_content = match.group(2).strip().strip("*")
            if inline_content:
                section_data[canonical].append(inline_content)
            continue
        if current_section is not None:
            cleaned_item = re.sub(r"^[-*•]\s+", "", line).strip()
            if cleaned_item:
                section_data[current_section].append(cleaned_item)

    final_output: list[str] = []
    for section in REQUIRED_SECTIONS:
        seen_items: set[str] = set()
        unique_items: list[str] = []
        for item in section_data[section]:
            key = item.lower()
            if key not in seen_items:
                seen_items.add(key)
                unique_items.append(item)
        final_output.append(f"{section}:")
        final_output.append(" ".join(unique_items) if unique_items else "Not mentioned")
        final_output.append("")

    return "\n".join(final_output).strip()


def parse_analysis(result: str) -> dict[str, str]:
    """Parse formatted analysis text into a dict keyed by section name."""
    sections: dict[str, str] = {s: "" for s in REQUIRED_SECTIONS}
    current_section: str | None = None

    for raw_line in result.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _HEADING_PATTERN.match(line)
        if match:
            canonical = SECTION_ALIASES.get(match.group(1).strip().lower())
            if canonical is not None:
                current_section = canonical
                content = match.group(2).strip()
                if content:
                    sections[current_section] = content
                continue
        if current_section is not None:
            if sections[current_section]:
                sections[current_section] += " " + line
            else:
                sections[current_section] = line

    for section in REQUIRED_SECTIONS:
        if not sections[section].strip():
            sections[section] = "Not mentioned"
    return sections


def extract_job_fit_score(score_text: str) -> int:
    """Extract an integer job-fit score clamped to [0, 100]."""
    cleaned = score_text.replace("%", "").replace("/100", "").replace("out of 100", "").strip()
    match = re.search(r"\d+", cleaned)
    if not match:
        return 0
    return max(0, min(int(match.group()), 100))