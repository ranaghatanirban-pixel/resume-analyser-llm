from __future__ import annotations

import re
from typing import Any

CAREER_TRACKS: list[dict[str, Any]] = [
    {
        "field": "AI / ML Engineering",
        "keywords": [
            "python", "pytorch", "tensorflow", "scikit-learn", "transformers",
            "nlp", "machine learning", "deep learning", "xgboost", "langchain",
            "llm", "hugging face", "peft", "lora", "computer vision",
        ],
        "reason": "Strong alignment with machine learning, model training, and Python AI tooling.",
    },
    {
        "field": "Data Analytics / Science",
        "keywords": [
            "sql", "pandas", "numpy", "power bi", "tableau", "excel",
            "data analysis", "statistics", "visualization", "matplotlib",
            "etl", "bigquery", "snowflake", "a/b testing", "python",
        ],
        "reason": "Well-suited for extracting insights, building dashboards, and data-driven decisions.",
    },
    {
        "field": "Full-Stack / Web Development",
        "keywords": [
            "javascript", "typescript", "react", "next.js", "node.js", "html",
            "css", "django", "flask", "fastapi", "rest", "graphql",
            "tailwind", "mongodb", "postgresql",
        ],
        "reason": "Matches modern frontend/backend web frameworks and API development skills.",
    },
    {
        "field": "Software / Backend Engineering",
        "keywords": [
            "python", "java", "c++", "c#", "go", "rust", "spring boot",
            "microservices", "api", "git", "postgresql", "redis",
            "system design", "oop", "algorithms",
        ],
        "reason": "Fits core software architecture, backend services, and scalable engineering.",
    },
    {
        "field": "Cloud & DevOps Engineering",
        "keywords": [
            "aws", "gcp", "azure", "docker", "kubernetes", "ci/cd",
            "terraform", "linux", "github actions", "ansible", "monitoring",
            "jenkins", "nginx", "bash",
        ],
        "reason": "Aligns with containerization, cloud infrastructure, and automated deployment.",
    },
    {
        "field": "Finance & Accounting",
        "keywords": [
            "finance", "accounting", "financial", "audit", "valuation", "tax",
            "excel", "bloomberg", "tally", "ifrs", "gaap", "budgeting",
            "forecasting", "risk",
        ],
        "reason": "Matches financial modeling, reporting, compliance, and analytical skills.",
    },
    {
        "field": "Human Resources",
        "keywords": [
            "recruitment", "talent acquisition", "hr", "onboarding", "payroll",
            "employee", "hris", "performance", "interviewing", "compliance",
            "training", "culture",
        ],
        "reason": "Fits people operations, talent sourcing, and organizational development.",
    },
    {
        "field": "Marketing & Growth",
        "keywords": [
            "seo", "sem", "marketing", "campaign", "google analytics", "content",
            "social media", "crm", "copywriting", "hubspot", "conversion",
            "branding", "ads",
        ],
        "reason": "Aligns with digital campaigns, audience growth, and performance analytics.",
    },
]


def _match_keywords(text_lower: str, keywords: list[str]) -> list[str]:
    matched: list[str] = []
    for kw in keywords:
        if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", text_lower):
            matched.append(kw.title() if len(kw) > 3 else kw.upper())
    return matched


def recommend_target_fields(
    resume_text: str,
    primary_field: str = "",
    top_n: int = 3,
) -> list[dict[str, Any]]:
    """Return the top N best-matching target career fields for the applicant."""
    lowered = resume_text.lower()
    primary_lower = primary_field.strip().lower()

    scored: list[dict[str, Any]] = []
    for track in CAREER_TRACKS:
        matched = _match_keywords(lowered, track["keywords"])
        base_score = 42 + min(len(matched) * 9, 48)
        # Boost if aligned with the primary extracted target field
        field_words = [w for w in track["field"].lower().split() if len(w) > 2]
        if primary_lower and primary_lower != "not mentioned":
            if any(w in primary_lower for w in field_words):
                base_score = min(97, base_score + 12)

        scored.append(
            {
                "field": track["field"],
                "match_pct": min(97, max(40, base_score)),
                "matched_skills": matched[:5],
                "reason": track["reason"],
            }
        )

    scored.sort(key=lambda item: (item["match_pct"], len(item["matched_skills"])), reverse=True)
    return scored[:top_n]


_MCQ_BANK: dict[str, list[dict[str, Any]]] = {
    "ai_ml": [
        {
            "question": "Why does LoRA (Low-Rank Adaptation) dramatically reduce fine-tuning memory compared to full fine-tuning?",
            "options": [
                "It freezes pretrained weights and trains small rank-decomposed adapter matrices",
                "It deletes 90% of the model layers before training",
                "It converts all weights to 1-bit integers during inference only",
                "It replaces self-attention with a linear regression layer",
            ],
            "answer_index": 0,
            "explanation": "LoRA keeps base weights frozen and injects trainable low-rank matrices (A and B), cutting trainable parameters by orders of magnitude.",
        },
        {
            "question": "Which metric is best suited when evaluating a highly imbalanced binary classifier (e.g., 1% fraud)?",
            "options": [
                "Raw Accuracy",
                "Precision-Recall AUC / F1 Score",
                "Mean Squared Error",
                "R-Squared",
            ],
            "answer_index": 1,
            "explanation": "Raw accuracy can be 99% by always predicting the majority class; PR-AUC and F1 capture minority-class performance.",
        },
        {
            "question": "What is the main purpose of setting `model.eval()` and `torch.no_grad()` during inference?",
            "options": [
                "To enable dropout and compute gradients faster",
                "To disable dropout/batchnorm updates and skip gradient tracking to save memory",
                "To re-initialize model weights randomly",
                "To export the model to ONNX automatically",
            ],
            "answer_index": 1,
            "explanation": "`eval()` switches layers like Dropout/BatchNorm to inference mode, and `no_grad()` prevents building autograd graphs.",
        },
        {
            "question": "In Transformer architectures, what does multi-head self-attention allow the model to do?",
            "options": [
                "Process tokens only from left to right one by one",
                "Attend to different representation subspaces and token relationships simultaneously",
                "Avoid using positional embeddings altogether",
                "Reduce vocabulary size to 256 tokens",
            ],
            "answer_index": 1,
            "explanation": "Multiple attention heads let the model capture syntactic, semantic, and positional relationships in parallel.",
        },
        {
            "question": "What is a common cause of overfitting when fine-tuning a small dataset, and how do you mitigate it?",
            "options": [
                "Too few epochs; fix by removing validation sets",
                "Memorizing training examples; fix with early stopping, dropout, weight decay, or data augmentation",
                "Learning rate is 0; fix by setting learning rate to 10.0",
                "Batch size is 1; fix by removing the tokenizer",
            ],
            "answer_index": 1,
            "explanation": "Regularization (weight decay, dropout), early stopping on validation loss, and cleaner data prevent memorization.",
        },
    ],
    "data": [
        {
            "question": "Which SQL clause filters groups *after* aggregation (`GROUP BY`)?",
            "options": ["WHERE", "HAVING", "ORDER BY", "DISTINCT"],
            "answer_index": 1,
            "explanation": "`WHERE` filters rows before grouping; `HAVING` filters aggregated groups after `GROUP BY`.",
        },
        {
            "question": "What is the key difference between `INNER JOIN` and `LEFT JOIN` in SQL?",
            "options": [
                "LEFT JOIN returns all rows from the left table even if there is no match in the right table",
                "INNER JOIN always returns more rows than LEFT JOIN",
                "LEFT JOIN drops NULL values automatically",
                "They are identical in PostgreSQL",
            ],
            "answer_index": 0,
            "explanation": "`LEFT JOIN` preserves unmatched rows from the left table with `NULL`s for right-table columns.",
        },
        {
            "question": "In Pandas, which method avoids chained indexing warnings when updating filtered rows?",
            "options": ["df[cond][col] = val", "df.loc[cond, col] = val", "df.iloc(cond)", "df.append()"],
            "answer_index": 1,
            "explanation": "`.loc[row_indexer, col_indexer]` performs a single explicit assignment without copy-vs-view ambiguity.",
        },
        {
            "question": "When a dataset has strong right skew (e.g., income), which measure of center is most robust?",
            "options": ["Mean", "Median", "Range", "Standard Deviation"],
            "answer_index": 1,
            "explanation": "The median is resistant to extreme high outliers, unlike the mean.",
        },
        {
            "question": "In an A/B test, what does a p-value < 0.05 typically indicate?",
            "options": [
                "There is a 95% probability the null hypothesis is true",
                "The observed difference is unlikely under the null hypothesis at the 5% significance level",
                "The sample size was too small",
                "The effect size is guaranteed to be huge",
            ],
            "answer_index": 1,
            "explanation": "A p-value < 0.05 means assuming no true difference (null), observing data this extreme has <5% probability.",
        },
    ],
    "web": [
        {
            "question": "Which HTTP status code indicates a resource was successfully created on a `POST` request?",
            "options": ["200 OK", "201 Created", "204 No Content", "304 Not Modified"],
            "answer_index": 1,
            "explanation": "`201 Created` specifically confirms a new resource was created by the request.",
        },
        {
            "question": "Why are React `key` props important when rendering lists?",
            "options": [
                "They encrypt component state",
                "They help React identify which items changed, were added, or removed during reconciliation",
                "They are required for CSS flexbox",
                "They automatically cache API calls",
            ],
            "answer_index": 1,
            "explanation": "Stable `key`s prevent unnecessary DOM re-creation and state bugs when list items reorder.",
        },
        {
            "question": "Which header/mechanism protects a REST API from unauthorized cross-origin browser requests?",
            "options": ["CORS (Cross-Origin Resource Sharing)", "GZIP compression", "ETag", "WebSockets"],
            "answer_index": 0,
            "explanation": "CORS headers (`Access-Control-Allow-Origin`) control which browser origins can read responses.",
        },
        {
            "question": "In FastAPI/REST APIs, why use Pydantic or schema validation at the boundary?",
            "options": [
                "To slow down requests",
                "To validate, coerce, and document incoming request payloads before business logic runs",
                "To replace the database entirely",
                "To bypass HTTPS",
            ],
            "answer_index": 1,
            "explanation": "Boundary validation catches malformed inputs early and returns clear `422` errors.",
        },
        {
            "question": "What does database indexing primarily improve, and at what trade-off?",
            "options": [
                "Faster reads at the cost of extra storage and slightly slower writes",
                "Faster writes with zero storage overhead",
                "Automatic UI rendering",
                "Smaller backup files",
            ],
            "answer_index": 0,
            "explanation": "Indexes speed up `SELECT`/`WHERE` lookups while adding write maintenance and disk space.",
        },
    ],
    "cloud": [
        {
            "question": "What is the main advantage of multi-stage Docker builds?",
            "options": [
                "They run multiple OS kernels inside one container",
                "They keep final images small by copying only runtime artifacts without build tools",
                "They disable container networking",
                "They require Kubernetes to run",
            ],
            "answer_index": 1,
            "explanation": "Multi-stage builds discard compilers and build caches, shrinking image size and attack surface.",
        },
        {
            "question": "In Kubernetes, what is the role of a `ReadinessProbe`?",
            "options": [
                "To restart a deadlocked pod",
                "To control whether a pod receives Service traffic",
                "To scale the cluster nodes",
                "To encrypt Secrets",
            ],
            "answer_index": 1,
            "explanation": "`ReadinessProbe` removes a pod from Service endpoints until it is ready to serve requests.",
        },
        {
            "question": "Why should secrets like `HF_TOKEN` never be baked into a Dockerfile `ENV` or committed to Git?",
            "options": [
                "They remain visible in image layers and Git history even if deleted in later layers/commits",
                "Docker refuses to build images with `ENV`",
                "Git automatically deletes `.env` files",
                "They slow down Python imports",
            ],
            "answer_index": 0,
            "explanation": "Image layers and Git commits are immutable history; secrets must be injected at runtime.",
        },
        {
            "question": "What does CI/CD stand for in modern DevOps workflows?",
            "options": [
                "Continuous Integration / Continuous Delivery (or Deployment)",
                "Centralized Infrastructure / Container Daemon",
                "Cloud Indexing / Code Debugging",
                "Container Isolation / Cluster Discovery",
            ],
            "answer_index": 0,
            "explanation": "CI automates building and testing on every change; CD automates safe release to environments.",
        },
        {
            "question": "Which practice follows the Principle of Least Privilege in cloud IAM?",
            "options": [
                "Giving every service `AdministratorAccess` for convenience",
                "Granting each role only the minimum permissions required for its task",
                "Sharing one root API key across all developers",
                "Disabling MFA on production accounts",
            ],
            "answer_index": 1,
            "explanation": "Scoped permissions limit blast radius if a credential or workload is compromised.",
        },
    ],
    "general": [
        {
            "question": "What is the time complexity of looking up a key in a Python `dict` (hash table) on average?",
            "options": ["O(n)", "O(log n)", "O(1)", "O(n^2)"],
            "answer_index": 2,
            "explanation": "Hash tables provide average `O(1)` constant-time lookup.",
        },
        {
            "question": "Why is version control branching (e.g., feature branches + Pull Requests) used in team projects?",
            "options": [
                "To isolate changes, enable code review, and run automated checks before merging to `main`",
                "To prevent anyone from reading the code",
                "To duplicate the database on every commit",
                "To avoid writing tests",
            ],
            "answer_index": 0,
            "explanation": "Feature branches + PRs keep `main` deployable and catch bugs during review/CI.",
        },
        {
            "question": "In the STAR method for behavioral interviews, what do the letters stand for?",
            "options": [
                "System, Test, Architecture, Release",
                "Situation, Task, Action, Result",
                "Strategy, Team, Analysis, Review",
                "Scope, Timeline, Audit, Report",
            ],
            "answer_index": 1,
            "explanation": "STAR structures concise behavioral stories around context, your actions, and measurable outcomes.",
        },
        {
            "question": "Which practice makes an automated test suite reliable and fast?",
            "options": [
                "Calling live paid external APIs in every unit test",
                "Mocking external network dependencies and testing deterministic logic locally",
                "Skipping assertions on edge cases",
                "Only running tests once a year",
            ],
            "answer_index": 1,
            "explanation": "Mocking external I/O keeps unit tests fast, deterministic, and runnable offline.",
        },
        {
            "question": "When debugging a production failure in a web app, what is the best first step?",
            "options": [
                "Immediately rewrite the entire codebase",
                "Inspect the server logs, stack trace, and recent deployment diff to isolate the root cause",
                "Delete the database",
                "Ignore the error until users stop reporting it",
            ],
            "answer_index": 1,
            "explanation": "Logs, tracebacks, and recent diffs pinpoint the failing component quickly and safely.",
        },
    ],
}


def _resolve_bank_key(target_field: str) -> str:
    lowered = target_field.lower()
    if any(k in lowered for k in ("ai", "ml", "machine learning", "nlp", "deep learning")):
        return "ai_ml"
    if any(k in lowered for k in ("data", "analytics", "analyst", "scientist", "bi")):
        return "data"
    if any(k in lowered for k in ("web", "full-stack", "fullstack", "frontend", "react", "javascript")):
        return "web"
    if any(k in lowered for k in ("cloud", "devops", "sre", "docker", "kubernetes", "infra")):
        return "cloud"
    return "general"


def generate_mock_test(target_field: str, skills_text: str = "") -> list[dict[str, Any]]:
    """Return 5 targeted multiple-choice mock test questions for the applicant's field."""
    bank_key = _resolve_bank_key(f"{target_field} {skills_text}")
    return list(_MCQ_BANK.get(bank_key, _MCQ_BANK["general"]))


def generate_interview_questions(
    target_field: str,
    skills_text: str = "",
    missing_skills_text: str = "",
) -> list[dict[str, str]]:
    """Return 5 tailored technical & behavioral interview questions with sample answers."""
    field_label = target_field if target_field and target_field != "Not mentioned" else "your target role"
    skills_clean = skills_text if skills_text and skills_text != "Not mentioned" else "your core technical stack"
    missing_clean = (
        missing_skills_text
        if missing_skills_text and missing_skills_text != "Not mentioned"
        else "cloud deployment and system scalability"
    )

    bank_key = _resolve_bank_key(f"{target_field} {skills_text}")

    domain_specific: dict[str, list[dict[str, str]]] = {
        "ai_ml": [
            {
                "category": "Technical",
                "question": "Walk me through how you evaluate and prevent hallucinations or formatting drift in an LLM pipeline.",
                "sample_answer": "Explain prompt constraints, deterministic decoding (`do_sample=False`), regex/schema post-processing, and automated evaluation metrics (exact-match section coverage, ROUGE, and regression test cases).",
            },
            {
                "category": "Architecture",
                "question": "When would you choose LoRA fine-tuning vs. prompt engineering or RAG for a domain task?",
                "sample_answer": "Use prompt engineering/RAG for fast iteration and dynamic external knowledge; choose LoRA when you need consistent output formatting, domain tone, or lower-latency smaller models.",
            },
        ],
        "data": [
            {
                "category": "Technical",
                "question": "How do you diagnose and fix a slow analytical SQL query running across millions of rows?",
                "sample_answer": "Inspect the `EXPLAIN ANALYZE` plan, check missing indexes or full table scans, filter early before joins, avoid `SELECT *`, and consider partitioning or materialized views.",
            },
            {
                "category": "Practical",
                "question": "Describe how you handle missing, duplicated, or inconsistent values before building a dashboard or model.",
                "sample_answer": "Profile null rates and outliers first, deduplicate on business keys, document imputation rules (median vs. category), and add data quality assertions.",
            },
        ],
        "web": [
            {
                "category": "Technical",
                "question": "How do you structure authentication, input validation, and error handling in a production web API?",
                "sample_answer": "Validate payloads at the boundary with strict schemas, use short-lived tokens/HTTP-only cookies, return structured 4xx/5xx responses without leaking stack traces, and log correlation IDs.",
            },
            {
                "category": "Architecture",
                "question": "What causes unnecessary re-renders or slow page loads in a modern web app, and how do you optimize them?",
                "sample_answer": "Identify heavy computations or unmemoized state updates, use caching/pagination, lazy-load heavy components, and measure with browser DevTools performance profiling.",
            },
        ],
        "cloud": [
            {
                "category": "Technical",
                "question": "How do you design a containerized app so it handles memory limits and healthchecks gracefully?",
                "sample_answer": "Set explicit cgroup memory awareness, use multi-stage slim images, expose lightweight `/healthz` endpoints, and externalize secrets via environment/secret managers.",
            },
            {
                "category": "Architecture",
                "question": "Walk through your CI/CD pipeline from `git push` to zero-downtime production rollout.",
                "sample_answer": "Run linting, unit tests, and vulnerability scans in CI; build an immutable tagged image; deploy via rolling or blue-green strategy with readiness probes and automated rollback.",
            },
        ],
        "general": [
            {
                "category": "Technical",
                "question": f"Which project from your resume best demonstrates your expertise in {field_label}, and what was the hardest technical trade-off?",
                "sample_answer": "State the problem, constraints (time/memory/cost), two options you considered, why you chose your approach, and the measurable result.",
            },
            {
                "category": "Architecture",
                "question": "How do you ensure code quality and reliability when shipping under tight deadlines?",
                "sample_answer": "Keep modules small and testable, write automated tests for core paths, handle external failures gracefully, and use clear error logging.",
            },
        ],
    }

    questions = list(domain_specific.get(bank_key, domain_specific["general"]))
    questions.extend(
        [
            {
                "category": "Core Stack",
                "question": f"Your resume highlights {skills_clean}. How have you applied these together in a real-world workflow?",
                "sample_answer": "Describe end-to-end data/request flow, how each tool solved a specific bottleneck, and any metrics (speedup, accuracy, or user impact) you achieved.",
            },
            {
                "category": "Skill Gap",
                "question": f"This role often requires {missing_clean}. How would you ramp up quickly or bridge this gap in your first 30 days?",
                "sample_answer": "Acknowledge the gap honestly, connect it to adjacent concepts you already know, and outline a concrete 2–4 week hands-on plan (building a small PoC or migrating an existing project).",
            },
            {
                "category": "Behavioral",
                "question": f"Tell me about a time a production bug or unexpected blocker threatened a {field_label} deliverable. How did you resolve it?",
                "sample_answer": "Use STAR: explain the Situation/impact, your Task, the specific debugging Actions (reproducing locally, checking logs, isolating variables), and the Result + preventative fix.",
            },
        ]
    )
    return questions
