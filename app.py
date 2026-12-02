from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from career_prep import (
    generate_interview_questions,
    generate_mock_test,
    recommend_target_fields,
)
from resume_parser import extract_text_from_pdf
from trained_model import (
    analyze_resume,
    can_run_local_model,
    extract_job_fit_score,
    get_hf_token,
    parse_analysis,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResumeAI — Smart Resume Analyser",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (gradient hero, card polish, badge colours) ─────────────────────
st.html("""
<style>
/* ── Hero banner ─────────────────────────────────────────── */
.hero-banner {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #ec4899 100%);
    padding: 2.3rem 2rem;
    border-radius: 20px;
    color: #fff;
    margin-bottom: 1.75rem;
    text-align: center;
    box-shadow: 0 12px 36px rgba(79, 70, 229, .28);
}
.hero-banner h1 {
    font-size: 2.5rem;
    font-weight: 800;
    margin: 0 0 .45rem;
    letter-spacing: -.5px;
    text-shadow: 0 2px 10px rgba(0, 0, 0, .18);
}
.hero-banner p {
    font-size: 1.05rem;
    opacity: .94;
    margin: 0 auto;
    max-width: 640px;
}

/* ── Metric & container cards ────────────────────────────── */
[data-testid="stMetric"] {
    border-radius: 14px;
    transition: transform .18s ease, box-shadow .18s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(79, 70, 229, .12);
}

/* ── Skill & role badge pills ────────────────────────────── */
.skill-pill {
    display: inline-block;
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: #fff;
    border-radius: 999px;
    padding: .24rem .78rem;
    font-size: .82rem;
    font-weight: 600;
    margin: .18rem .2rem;
    box-shadow: 0 2px 6px rgba(79, 70, 229, .22);
}
.match-pill {
    display: inline-block;
    background: rgba(99, 102, 241, .14);
    color: #818cf8;
    border: 1px solid rgba(99, 102, 241, .35);
    border-radius: 999px;
    padding: .15rem .55rem;
    font-size: .75rem;
    font-weight: 600;
    margin: .12rem .14rem;
}
.rank-badge {
    display: inline-block;
    background: linear-gradient(90deg, #10b981, #059669);
    color: #fff;
    border-radius: 999px;
    padding: .15rem .65rem;
    font-size: .75rem;
    font-weight: 700;
    margin-bottom: .45rem;
}

/* ── Gauge container ─────────────────────────────────────── */
.gauge-wrap {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 100%;
}

/* ── Upload dropzone ─────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border-radius: 16px;
}

/* ── Download button ─────────────────────────────────────── */
[data-testid="stDownloadButton"] > button {
    background: linear-gradient(90deg,#667eea,#764ba2);
    color: #fff;
    border: none;
    border-radius: 10px;
    font-weight: 700;
}
[data-testid="stDownloadButton"] > button:hover {
    opacity: .88;
    transform: translateY(-1px);
}

/* ── Sidebar polish ──────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#1a1a2e 0%,#16213e 60%,#0f3460 100%);
    color: #e0e0ff;
}
[data-testid="stSidebar"] * { color: #e0e0ff !important; }
[data-testid="stSidebar"] .stMarkdown a { color: #a78bfa !important; }

/* ── Status widget ───────────────────────────────────────── */
[data-testid="stStatusWidget"] { border-radius: 12px; }

/* ── HF auth banner ──────────────────────────────────────── */
.hf-banner {
    background: linear-gradient(90deg,#ff9a44,#fc6076);
    color: #fff;
    padding: 1rem 1.4rem;
    border-radius: 14px;
    margin-bottom: 1.2rem;
    font-weight: 600;
    font-size: .95rem;
}
</style>
""")

# ── Paths ──────────────────────────────────────────────────────────────────────
SAMPLE_DIR = Path(__file__).resolve().parent / "sample_resumes"


# ── Helpers ────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_cached_model():
    """Load and cache the local Gemma + LoRA model across Streamlit reruns."""
    from trained_model import load_model_and_tokenizer

    return load_model_and_tokenizer()


@st.cache_data(max_entries=32, show_spinner=False)
def extract_resume_text_cached(pdf_bytes: bytes) -> str:
    """Cache PDF text extraction keyed by file bytes."""
    return extract_text_from_pdf(pdf_bytes)


def split_items(text: str) -> list[str]:
    """Split a comma- or bullet-separated field into clean items."""
    if not text or text.strip().lower() == "not mentioned":
        return []
    return [item.strip(" •-*") for item in text.split(",") if item.strip(" •-*")]


def build_score_gauge_spec(score: int) -> dict:
    """Build an ECharts gauge configuration for the job fit score."""
    if score >= 75:
        accent = "#22C55E"
    elif score >= 50:
        accent = "#F59E0B"
    else:
        accent = "#EF4444"

    return {
        "series": [
            {
                "type": "gauge",
                "startAngle": 200,
                "endAngle": -20,
                "min": 0,
                "max": 100,
                "splitNumber": 5,
                "progress": {"show": True, "width": 14, "itemStyle": {"color": accent}},
                "pointer": {"show": False},
                "axisLine": {"lineStyle": {"width": 14}},
                "axisTick": {"show": False},
                "splitLine": {"show": False},
                "axisLabel": {"show": False},
                "anchor": {"show": False},
                "title": {
                    "show": True,
                    "offsetCenter": [0, "65%"],
                    "fontSize": 13,
                    "color": "#888",
                },
                "detail": {
                    "valueAnimation": True,
                    "offsetCenter": [0, "5%"],
                    "fontSize": 28,
                    "fontWeight": "bold",
                    "formatter": "{value}/100",
                    "color": accent,
                },
                "data": [{"value": score, "name": "Job fit score"}],
            }
        ]
    }


def init_session_state() -> None:
    """Initialize session state defaults in one place."""
    st.session_state.setdefault("analysis_cache", {})
    st.session_state.setdefault("active_resume_key", None)


# ── Session init ───────────────────────────────────────────────────────────────
init_session_state()

# ── Hugging Face token check ───────────────────────────────────────────────────
hf_token: str | None = get_hf_token()

# ── Sidebar ────────────────────────────────────────────────────────────────────
sample_files = sorted(SAMPLE_DIR.glob("*.pdf")) if SAMPLE_DIR.is_dir() else []
sample_options: dict[str, Path | None] = {"None (upload your own PDF)": None}
for sample_path in sample_files:
    label = sample_path.stem.replace("_", " ").title()
    sample_options[label] = sample_path

with st.sidebar:
    st.markdown("## 📄 ResumeAI")
    st.caption("Structured resume analysis powered by **Gemma 2B + LoRA**.")

    st.divider()

    # HF Token input & status in sidebar
    st.text_input(
        "Hugging Face token (optional override)",
        type="password",
        key="hf_token_override",
        placeholder="hf_...",
        help="Get a READ token at huggingface.co/settings/tokens after accepting google/gemma-2b-it.",
    )
    hf_token = get_hf_token()
    local_ok = can_run_local_model()
    if hf_token:
        mode_label = "💻 Local Gemma 2B" if local_ok else "☁️ Cloud safe mode"
        st.success(f"🔑 HF token loaded · {mode_label}", icon=":material/check_circle:")
    else:
        mode_hint = "paste above or set `HF_TOKEN` in secrets"
        st.warning(f"⚠️ No HF token — {mode_hint}", icon=":material/key:")
        with st.expander("How to add your token"):
            st.markdown(
                "1. Accept the licence at [huggingface.co/google/gemma-2b-it](https://huggingface.co/google/gemma-2b-it)\n"
                "2. Get a READ token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)\n"
                "3. Paste it above, or add to `.streamlit/secrets.toml`:\n"
                "```toml\nHF_TOKEN = \"hf_...\"\n```"
            )

    st.divider()

    selected_sample_label = st.selectbox(
        "Sample resume",
        options=list(sample_options.keys()),
        key="sample_resume_choice",
        help="Pick a bundled sample PDF or leave unselected to upload your own.",
    )

    st.divider()
    st.subheader("✨ Capabilities")
    st.markdown(
        "- Candidate & target role extraction\n"
        "- Education & experience summary\n"
        "- Skills & missing skills detection\n"
        "- Job fit score (0–100)\n"
        "- Downloadable plain-text report"
    )

    st.subheader("🧠 Model stack")
    st.caption("Gemma 2B Instruct · PEFT LoRA · PyMuPDF · Streamlit")

# ── Hero banner ────────────────────────────────────────────────────────────────
st.html("""
<div class="hero-banner">
  <h1>🎯 AI Resume Analyser</h1>
  <p>Upload a resume PDF and get an instant structured candidate assessment
     powered by a fine-tuned Gemma 2B + LoRA model.</p>
</div>
""")

# ── File upload ────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload resume PDF",
    type=["pdf"],
    key="resume_uploader",
    help="Select a text-based PDF resume (not scanned images).",
)

pdf_bytes: bytes | None = None
file_name: str | None = None

if uploaded_file is not None:
    pdf_bytes = uploaded_file.getvalue()
    file_name = uploaded_file.name
elif sample_options.get(selected_sample_label) is not None:
    sample_path = sample_options[selected_sample_label]
    if sample_path is not None and sample_path.is_file():
        pdf_bytes = sample_path.read_bytes()
        file_name = sample_path.name

# ── Main analysis flow ─────────────────────────────────────────────────────────
if pdf_bytes is not None and file_name is not None:
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()
    resume_key = f"{file_name}:{file_hash}"
    file_size_kb = len(pdf_bytes) / 1024

    with st.container(border=True):
        info_col, action_col = st.columns([3, 1], vertical_alignment="center")
        with info_col:
            st.markdown(f"**📎 {file_name}**")
            st.caption(f"Ready for analysis · {file_size_kb:.1f} KB")
        with action_col:
            analyze_clicked = st.button(
                "Analyse resume",
                key="analyze_btn",
                type="primary",
                icon=":material/analytics:",
                width="stretch",
            )

    if analyze_clicked:
        with st.status("🔍 Analysing resume...", expanded=True) as status:
            st.write("Extracting text from PDF…")
            resume_text = extract_resume_text_cached(pdf_bytes)

            if not resume_text.strip():
                status.update(label="Could not extract readable text", state="error")
                st.error(
                    "The PDF does not contain selectable text. "
                    "Scanned or image-only PDFs require OCR.",
                    icon=":material/error:",
                )
            else:
                try:
                    if can_run_local_model():
                        st.write("Loading Gemma 2B + LoRA model (first run may take ~1 min)…")
                        get_cached_model()
                    else:
                        st.write("Running cloud-safe analysis (low-RAM host detected)…")

                    st.write("Generating structured analysis…")
                    raw_result = analyze_resume(resume_text)
                    sections = parse_analysis(raw_result)
                except Exception as exc:
                    exc_str = str(exc)
                    status.update(label="Model load failed", state="error")

                    # ── Gated / auth errors ───────────────────────────────
                    is_gated = any(k in exc_str for k in (
                        "GatedRepoError", "gated", "401", "403",
                        "Cannot access gated repo", "HTTPStatusError",
                        "token", "credential",
                    ))
                    if is_gated:
                        st.error(
                            "**🔒 Hugging Face authentication failed**\n\n"
                            "The model `google/gemma-2b-it` is **gated** — you need to:\n\n"
                            "1. ✅ [Accept the Gemma licence](https://huggingface.co/google/gemma-2b-it) "
                            "(one-time, free, click **Agree and access repository**)\n"
                            "2. 🔑 Get a **READ** token at "
                            "[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)\n"
                            "3. 📋 Add it to your deployment secrets:\n"
                            "   - **Streamlit Cloud:** App → ⋮ → Settings → Secrets → "
                            "`HF_TOKEN = \"hf_...\"`\n"
                            "   - **HF Spaces:** Settings → Variables and secrets → "
                            "`HF_TOKEN = \"hf_...\"`\n"
                            "4. 🔄 **Reboot the app** after saving the secret",
                            icon=":material/lock:",
                        )
                    else:
                        st.error(
                            f"**Model error:** {exc_str[:400]}\n\n"
                            "Check the app logs for the full traceback.",
                            icon=":material/error:",
                        )
                    st.stop()
                else:
                    pass  # fall through only on success

                st.session_state["analysis_cache"][resume_key] = {
                    "resume_text": resume_text,
                    "raw_result": raw_result,
                    "sections": sections,
                }
                st.session_state["active_resume_key"] = resume_key
                status.update(label="✅ Analysis complete!", state="complete")

    cached_entry = st.session_state["analysis_cache"].get(resume_key)
    if cached_entry is not None:
        resume_text = cached_entry["resume_text"]
        raw_result = cached_entry["raw_result"]
        sections = cached_entry["sections"]
        score = extract_job_fit_score(sections.get("Job Fit Score", "0"))

        st.subheader("📊 Assessment overview", divider="rainbow")

        # ── Top metrics row ──────────────────────────────────────────────────
        metric_col1, metric_col2, gauge_col = st.columns([1, 1, 1.2])
        with metric_col1:
            st.metric(
                "👤 Candidate",
                sections.get("Candidate Name", "Not mentioned"),
                border=True,
            )
        with metric_col2:
            st.metric(
                "🎯 Target field",
                sections.get("Target Field", "Not mentioned"),
                border=True,
            )
        with gauge_col:
            with st.container(border=True):
                try:
                    st.echarts_chart(
                        build_score_gauge_spec(score),
                        height=190,
                        alt=f"Job fit score gauge showing {score} out of 100",
                    )
                except AttributeError:
                    # Fallback for older Streamlit versions without echarts_chart
                    import plotly.graph_objects as go  # type: ignore

                    color = "#22C55E" if score >= 75 else ("#F59E0B" if score >= 50 else "#EF4444")
                    fig = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=score,
                            title={"text": "Job fit score"},
                            gauge={
                                "axis": {"range": [0, 100]},
                                "bar": {"color": color},
                            },
                        )
                    )
                    fig.update_layout(height=200, margin={"t": 40, "b": 0, "l": 20, "r": 20})
                    st.plotly_chart(fig, alt="Job fit score gauge")

        # ── Education / Experience ───────────────────────────────────────────
        edu_col, exp_col = st.columns(2)
        with edu_col:
            with st.container(border=True):
                st.markdown("**:material/school: Education**")
                st.write(sections.get("Education", "Not mentioned"))
        with exp_col:
            with st.container(border=True):
                st.markdown("**:material/work: Experience**")
                st.write(sections.get("Experience", "Not mentioned"))

        # ── Skills badges ────────────────────────────────────────────────────
        with st.container(border=True):
            st.markdown("**:material/build: Skills**")
            skills_text = sections.get("Skills", "Not mentioned")
            skill_items = split_items(skills_text)
            if skill_items and len(skill_items) <= 25:
                pills_html = "".join(
                    f'<span class="skill-pill">{s}</span>' for s in skill_items
                )
                st.html(f"<div>{pills_html}</div>")
            else:
                st.write(skills_text)

        # ── Strengths / Missing skills ───────────────────────────────────────
        str_col, gap_col = st.columns(2)
        with str_col:
            st.success(
                sections.get("Strengths", "Not mentioned"),
                icon=":material/thumb_up:",
            )
        with gap_col:
            st.warning(
                sections.get("Missing Skills", "Not mentioned"),
                icon=":material/trending_up:",
            )

        # ── 3 Best Target Fields Applicable ──────────────────────────────────
        st.subheader("🧭 3 best target fields for you", divider="violet")
        recommended_fields = recommend_target_fields(
            resume_text,
            primary_field=sections.get("Target Field", ""),
            top_n=3,
        )
        field_cols = st.columns(3)
        rank_labels = ["#1 Best Match", "#2 Strong Fit", "#3 Good Fit"]
        for idx, rec in enumerate(recommended_fields):
            with field_cols[idx]:
                with st.container(border=True, height="stretch"):
                    st.html(f'<span class="rank-badge">{rank_labels[idx]}</span>')
                    st.markdown(f"**{rec['field']}**")
                    st.progress(rec["match_pct"] / 100, text=f"{rec['match_pct']}% profile match")
                    st.caption(rec["reason"])
                    if rec["matched_skills"]:
                        pills = "".join(
                            f'<span class="match-pill">{sk}</span>' for sk in rec["matched_skills"]
                        )
                        st.html(f"<div>{pills}</div>")

        # ── Tabs: Mock Test, Interview Prep, Report, Raw Resume ──────────────
        st.subheader("🎓 Mock test & interview preparation", divider="blue")
        primary_target = (
            sections.get("Target Field", "Not mentioned")
            if sections.get("Target Field", "Not mentioned") != "Not mentioned"
            else recommended_fields[0]["field"]
        )
        mock_questions = generate_mock_test(primary_target, sections.get("Skills", ""))
        interview_questions = generate_interview_questions(
            primary_target,
            sections.get("Skills", ""),
            sections.get("Missing Skills", ""),
        )

        tab_quiz, tab_interview, tab_report, tab_resume = st.tabs(
            [
                "📝 Mock test quiz",
                "💬 Interview questions",
                "📋 Structured report",
                "📄 Extracted resume text",
            ]
        )

        with tab_quiz:
            st.caption(f"5-question practice quiz tailored for **{primary_target}**.")
            quiz_form_key = f"mock_quiz_{file_hash[:12]}"
            quiz_result_key = f"mock_quiz_result_{file_hash[:12]}"
            with st.form(key=quiz_form_key):
                user_answers: list[int | None] = []
                for q_idx, q in enumerate(mock_questions):
                    st.markdown(f"**Q{q_idx + 1}. {q['question']}**")
                    choice = st.radio(
                        f"Select answer for Q{q_idx + 1}",
                        options=list(range(len(q["options"]))),
                        format_func=lambda i, opts=q["options"]: opts[i],
                        index=None,
                        key=f"quiz_q_{file_hash[:12]}_{q_idx}",
                        label_visibility="collapsed",
                    )
                    user_answers.append(choice)
                    if q_idx < len(mock_questions) - 1:
                        st.divider()

                submitted_quiz = st.form_submit_button(
                    "Submit mock test",
                    type="primary",
                    icon=":material/quiz:",
                    width="stretch",
                )

            if submitted_quiz:
                st.session_state[quiz_result_key] = user_answers

            saved_answers = st.session_state.get(quiz_result_key)
            if saved_answers is not None:
                correct_count = sum(
                    1
                    for q, ans in zip(mock_questions, saved_answers)
                    if ans is not None and ans == q["answer_index"]
                )
                total_q = len(mock_questions)
                pct = int((correct_count / total_q) * 100) if total_q else 0
                if pct >= 80:
                    st.success(
                        f"Great job! You scored **{correct_count}/{total_q} ({pct}%)**.",
                        icon=":material/emoji_events:",
                    )
                elif pct >= 50:
                    st.info(
                        f"Solid effort! You scored **{correct_count}/{total_q} ({pct}%)**.",
                        icon=":material/thumb_up:",
                    )
                else:
                    st.warning(
                        f"You scored **{correct_count}/{total_q} ({pct}%)** — review the explanations below.",
                        icon=":material/school:",
                    )

                for q_idx, (q, ans) in enumerate(zip(mock_questions, saved_answers)):
                    correct_opt = q["options"][q["answer_index"]]
                    if ans == q["answer_index"]:
                        st.markdown(f"✅ **Q{q_idx + 1}:** Correct — {q['explanation']}")
                    else:
                        chosen = q["options"][ans] if ans is not None else "Not answered"
                        st.markdown(
                            f"❌ **Q{q_idx + 1}:** Your answer: *{chosen}* | "
                            f"Correct: **{correct_opt}** — {q['explanation']}"
                        )

        with tab_interview:
            st.caption(
                f"Tailored technical & behavioral interview questions for **{primary_target}**."
            )
            for idx, item in enumerate(interview_questions, start=1):
                with st.container(border=True):
                    st.markdown(f"**{idx}. [{item['category']}] {item['question']}**")
                    with st.expander("View key talking points / sample answer"):
                        st.write(item["sample_answer"])

        with tab_report:
            st.code(raw_result, language="text")
        with tab_resume:
            st.text(resume_text)

        full_report = (
            raw_result
            + "\n\n--- TOP 3 RECOMMENDED TARGET FIELDS ---\n"
            + "\n".join(
                f"{i + 1}. {r['field']} ({r['match_pct']}% match) — {r['reason']}"
                for i, r in enumerate(recommended_fields)
            )
            + "\n\n--- INTERVIEW PREPARATION QUESTIONS ---\n"
            + "\n".join(
                f"{i + 1}. [{q['category']}] {q['question']}\n   Tip: {q['sample_answer']}"
                for i, q in enumerate(interview_questions)
            )
        )

        st.download_button(
            label="⬇️ Download full analysis & interview prep report",
            data=full_report,
            file_name=f"{Path(file_name).stem}_analysis.txt",
            mime="text/plain",
            width="stretch",
            key="download_report_btn",
        )
else:
    st.info(
        "Upload a PDF resume above or select a sample resume in the sidebar to begin.",
        icon=":material/upload_file:",
    )
    feat_c1, feat_c2, feat_c3 = st.columns(3)
    with feat_c1:
        with st.container(border=True, height="stretch"):
            st.markdown("**:material/analytics: Structured AI assessment**")
            st.caption("Extracts education, experience, skills, missing gaps, and a 0–100 job fit gauge.")
    with feat_c2:
        with st.container(border=True, height="stretch"):
            st.markdown("**:material/explore: Top 3 target fields**")
            st.caption("Ranks the 3 best-fitting career tracks for your resume with match percentages.")
    with feat_c3:
        with st.container(border=True, height="stretch"):
            st.markdown("**:material/quiz: Mock test & interview prep**")
            st.caption("Interactive 5-question quiz + tailored interview questions with sample answers.")

# ── About expander ─────────────────────────────────────────────────────────────
st.divider()
with st.expander("ℹ️ About ResumeAI"):
    st.markdown(
        "ResumeAI extracts text from PDF resumes with **PyMuPDF** and runs a "
        "**Gemma 2B Instruct** model fine-tuned with **LoRA (PEFT)** to produce "
        "eight structured fields: *Candidate Name, Target Field, Education, Experience, "
        "Skills, Strengths, Missing Skills,* and *Job Fit Score*.\n\n"
        "**Model adapter:** `riju12/resume-analyser-gemma-lora` (auto-falls back "
        "to local `gemma-resume-analyser/` if present).\n\n"
        "**HF authentication:** Required to download `google/gemma-2b-it`. "
        "Add your token to `.streamlit/secrets.toml` as `HF_TOKEN = \"hf_...\"` "
        "or export `HF_TOKEN` as an environment variable."
    )

# ── Footer ─────────────────────────────────────────────────────────────────────
st.html("""
<div style="text-align:center;margin-top:2rem;padding:1.2rem;
            border-top:1px solid rgba(128,128,128,.2);
            color:#888;font-size:.82rem;">
  Built with ❤️ using Streamlit · Gemma 2B · PEFT LoRA · PyMuPDF<br>
  <a href="https://github.com/ranaghatanirban-pixel/resume-analyser-llm"
     style="color:#a78bfa;text-decoration:none;">
    ⭐ Star on GitHub
  </a>
</div>
""")
