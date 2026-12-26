"""
GenAI BI Copilot - Milestones 7 + 8: interactive Streamlit application

Run (from the folder that contains BOTH app.py and bi_copilot_milestone4.py):

    pip install streamlit plotly
    streamlit run app.py

The app only handles the interface. All the logic (Text-to-SQL, validation, Databricks,
insights, number checks, charts, KPI cards, conversation memory) lives in the backend file,
which also holds your keys and token.
"""

import importlib
import inspect

import pandas as pd
import streamlit as st

BACKEND_MODULE = "bi_copilot_milestone4"     # backend file name without ".py"
bi = importlib.import_module(BACKEND_MODULE)

st.set_page_config(page_title="BI Copilot", page_icon="📊", layout="wide")

EXAMPLE_QUESTIONS = list(bi.BUSINESS_QUESTIONS) + [
    "What were bike sales in the UK in 2019?",
    "Which salesperson has the highest profit margin?",
    "Top 5 resellers by revenue",
]


# ----------------------------------------------------------------------------------
# Small helpers (written to work across Streamlit versions)
# ----------------------------------------------------------------------------------

def stretch(fn) -> dict:
    """Keyword argument that makes a widget fill the width, for old and new Streamlit."""
    try:
        p = inspect.signature(fn).parameters.get("width")
        # new Streamlit: width accepts "stretch" and defaults to a string; old: no width / int default
        if p is not None and isinstance(p.default, str):
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


def pretty(name) -> str:
    return str(name).replace("_", " ").strip().capitalize()


def stretch_button(label: str, key: str, on_click=None, args=None) -> bool:
    return st.button(label, key=key, on_click=on_click, args=args, **stretch(st.button))


def ask(question: str):
    """Button callback: queue a question (used by examples and follow-up suggestions)."""
    st.session_state.pending = question


def clear_conversation():
    st.session_state.turns = []


def show_table(df: pd.DataFrame):
    """Show a DataFrame with thousands separators, falling back to the plain table."""
    fmt = {}
    for c in df.columns:
        name = str(c).lower()
        if pd.api.types.is_float_dtype(df[c]):
            fmt[c] = "{:,.2f}"
        elif (pd.api.types.is_integer_dtype(df[c])
              and not any(h in name for h in ("year", "month", "key", "quarter"))):
            fmt[c] = "{:,}"
    data = df
    try:
        data = df.style.format(fmt, na_rep="-")
    except Exception:
        pass
    st.dataframe(data, hide_index=True, **stretch(st.dataframe))


def config_problems() -> list:
    problems = []
    if "PASTE" in bi.OPENAI_API_KEY:
        problems.append("The OpenAI key is not set. Edit OPENAI_API_KEY in the backend file.")
    if "PASTE" in bi.DATABRICKS_ACCESS_TOKEN:
        problems.append("The Databricks token is not set. Edit DATABRICKS_ACCESS_TOKEN in the backend file.")
    return problems


@st.cache_resource(show_spinner="Connecting to OpenAI and Databricks...")
def init_backend() -> dict:
    """Runs once per server session: checks both connections and loads exact filter values."""
    status = {"openai": False, "databricks": False, "errors": []}
    try:
        bi.client.models.list()
        status["openai"] = True
    except Exception as e:
        status["errors"].append(f"OpenAI: {str(e)[:250]}")
    try:
        bi.run_query("SELECT 1 AS ok")
        status["databricks"] = True
        bi.load_filter_values_from_databricks()
    except Exception as e:
        status["errors"].append(f"Databricks: {str(e)[:250]}")
    return status


# ----------------------------------------------------------------------------------
# Rendering one answer
# ----------------------------------------------------------------------------------

def render_kpis(res: dict, facts: dict):
    kpis = res.get("kpis")
    if kpis is None:
        kpis = bi.build_kpis(res["df"], facts)
    if not kpis:
        return
    for col, k in zip(st.columns(len(kpis)), kpis):
        col.metric(k["label"], k["value"], help=k.get("help"))


def render_chart(res: dict, facts: dict, key: str):
    df = res["df"]
    opts = bi.chart_metric_options(df)
    metric = None
    if len(opts) > 1:
        default = bi.default_chart_metric(df, facts)
        metric = st.selectbox("Chart metric", opts, index=opts.index(default),
                              key=f"metric_{key}", format_func=pretty)
    fig, desc = bi.build_chart(df, facts, metric)
    if fig is not None:
        st.plotly_chart(fig, key=f"chart_{key}", **stretch(st.plotly_chart))
        st.caption(desc)


def render_answer(res: dict, key: str, show_followups: bool = False):
    status = res["status"]

    if status == "ok" and res.get("insight"):
        ins = res["insight"]
        facts = res.get("facts") or bi.compute_facts(res["df"], res.get("sql"))
        tab_answer, tab_data, tab_sql = st.tabs(["Answer", "Results table", "SQL query"])

        with tab_answer:
            if ins["headline"]:
                st.markdown(f"#### {ins['headline']}")
            if ins["answer"]:
                st.write(ins["answer"])
            render_kpis(res, facts)
            render_chart(res, facts, key)
            if ins.get("management_summary"):
                st.info(ins["management_summary"])
            if ins.get("key_findings"):
                st.markdown("**Key findings**")
                st.markdown("\n".join(f"- {x}" for x in ins["key_findings"]))
            if ins.get("performance_gaps"):
                st.markdown("**Performance gaps**")
                st.markdown("\n".join(f"- {x}" for x in ins["performance_gaps"]))
            if ins.get("hypotheses_to_investigate"):
                st.markdown("**Worth investigating** (possible explanations, not findings)")
                st.markdown("\n".join(f"- {x}" for x in ins["hypotheses_to_investigate"]))
            if ins.get("caveats"):
                st.markdown("**Caveats**")
                st.markdown("\n".join(f"- {x}" for x in ins["caveats"]))
            if ins.get("source") == "error":
                st.warning("The data was retrieved, but the AI analysis could not be generated: "
                           f"{ins.get('error', 'unknown error')}")
            chk = res.get("insight_check") or {"checked": 0, "unverified": []}
            if chk["unverified"]:
                st.warning(
                    f"{len(chk['unverified'])} figure(s) in this analysis could not be matched to the "
                    "query results. Check them against the table before sharing: "
                    + "; ".join(u["number"] for u in chk["unverified"]))
            elif ins.get("source") == "llm":
                st.caption(f"✓ {chk['checked']} figures in this analysis were verified against the query results.")

        with tab_data:
            df = res["df"]
            show_table(df)
            st.caption(f"{res['rows']:,} rows")
            st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                               file_name="bi_copilot_results.csv", mime="text/csv",
                               key=f"download_{key}")

        with tab_sql:
            st.code(res["sql"], language="sql")
            if res.get("explanation"):
                st.caption(f"How the question was interpreted: {res['explanation']}")

        timing = res.get("total_seconds", res["seconds"])
        st.caption(f"Answered in {timing}s")

        followups = [q for q in ins.get("follow_up_questions", []) if isinstance(q, str) and q.strip()]
        if show_followups and followups:
            st.markdown("**You could also ask** (click to ask)")
            for j, fq in enumerate(followups[:3]):
                stretch_button(fq, key=f"followup_{key}_{j}", on_click=ask, args=(fq,))

    elif status == "unsupported":
        st.info(res["explanation"] or "That question can't be answered from the sales data.")
        st.caption("Try asking about sales by year, product category, region, product, "
                   "salesperson or reseller (data covers 2017-07 to 2020-05).")

    elif status == "rejected":
        st.error("The generated SQL did not pass the safety checks, so it was not run.")
        with st.expander("Details"):
            st.write(res["error"])
            if res["sql"]:
                st.code(res["sql"], language="sql")

    elif status == "sql_error":
        st.error("The query could not be run. Try rephrasing the question.")
        with st.expander("Details"):
            st.write(res["error"])
            if res["sql"]:
                st.code(res["sql"], language="sql")

    elif status == "connection_error":
        st.error("Could not reach Databricks. Check the token, hostname and HTTP path in the backend "
                 "file, and that the SQL warehouse is available.")
        with st.expander("Details"):
            st.write(res["error"])

    elif status == "llm_error":
        st.error("Could not reach OpenAI. Check the API key and your connection, then try again.")
        with st.expander("Details"):
            st.write(res["error"])

    else:
        st.error(f"Unexpected status: {status}")


# ----------------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------------

if "turns" not in st.session_state:
    st.session_state.turns = []          # [{"question": str, "result": dict}, ...]
if "pending" not in st.session_state:
    st.session_state.pending = None      # question queued by a button

problems = config_problems()
status = None if problems else init_backend()

with st.sidebar:
    st.title("📊 BI Copilot")
    st.caption("Ask business questions about AdventureWorks sales "
               "(orders from 2017-07 to 2020-05).")

    if problems:
        for p in problems:
            st.error(p)
    elif status:
        st.markdown(f"{'🟢' if status['openai'] else '🔴'} OpenAI  \n"
                    f"{'🟢' if status['databricks'] else '🔴'} Databricks")
        for err in status["errors"]:
            st.error(err)
        if status["errors"] and stretch_button("Retry connection", key="retry"):
            st.cache_resource.clear()
            st.rerun()

    st.subheader("Try a question")
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        stretch_button(q, key=f"example_{i}", on_click=ask, args=(q,))

    st.subheader("Settings")
    st.session_state.setdefault("use_context", True)
    use_context = st.toggle("Remember the conversation", key="use_context",
                            help="On = follow-ups like 'break that down by region' or 'what about 2019?' "
                                 "are understood using your last few questions.")
    st.session_state.setdefault("send_full", bi.INSIGHT_DATA_MODE == "full")
    send_full = st.toggle("Send full result table to OpenAI", key="send_full",
                          help="Off = only the 5 highest and 5 lowest rows are sent for the analysis.")
    bi.INSIGHT_DATA_MODE = "full" if send_full else "summary"

    memory_note = st.empty()     # filled at the end of the script, once the latest answer exists
    clear_slot = st.empty()

st.title("BI Copilot")
st.caption("Ask a question in plain English. The copilot writes the SQL, runs it on Databricks, "
           "charts the result, and explains it using only the numbers returned.")

if problems:
    st.error("Setup needed before the app can run:\n\n" + "\n\n".join(f"- {p}" for p in problems))
    st.stop()

# the question box is created BEFORE the history so we know whether a new question is coming
question = st.chat_input("Ask a business question...")
if st.session_state.pending:
    question, st.session_state.pending = st.session_state.pending, None

if not st.session_state.turns and not question:
    st.info("Pick an example from the sidebar or type a question below, for example: "
            "*Which territories generate the highest sales?* You can then ask follow-ups such as "
            "*break that down by year*.")

n_turns = len(st.session_state.turns)
for i, turn in enumerate(st.session_state.turns):
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        render_answer(turn["result"], key=str(i), show_followups=(i == n_turns - 1 and not question))

if question:
    history = bi.build_history(st.session_state.turns) if use_context else None
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Writing SQL, querying Databricks and analysing the result..."):
            try:
                result = bi.answer_question(question, history=history)
            except Exception as e:                 # never show a raw traceback to the user
                result = {"status": "sql_error", "question": question, "sql": "",
                          "explanation": "", "df": None, "rows": 0, "seconds": 0,
                          "error": f"Unexpected error: {str(e)[:300]}"}
        render_answer(result, key=str(n_turns), show_followups=True)
    st.session_state.turns.append({"question": question, "result": result})

# drawn last so they reflect the newest answer
if st.session_state.turns:
    remembered = len(bi.build_history(st.session_state.turns)) // 2
    if use_context and remembered:
        memory_note.caption(f"🧠 Remembering your last {remembered} question(s)")
    with clear_slot.container():
        stretch_button("Clear conversation", key="clear", on_click=clear_conversation)