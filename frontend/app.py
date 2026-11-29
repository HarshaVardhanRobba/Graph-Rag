"""Part 3B: the Streamlit UI. Chat, Explore and Stats pages over the Graph RAG API."""

import streamlit as st

from frontend.services.backend_client import api_get, api_post, get_backend_health, path_part

st.set_page_config(page_title="Graph RAG", page_icon="🔗", layout="wide")

LABEL_COLORS = {
    "Paper": "#e8eaf6",
    "Author": "#fce4ec",
    "Method": "#e3f2fd",
    "Dataset": "#e8f5e9",
    "Task": "#fff8e1",
    "Metric": "#f3e5f5",
}


# ---------------------------------------------------------------------------
# 3B.2 Sidebar
# ---------------------------------------------------------------------------
@st.cache_data(ttl=15, show_spinner=False)
def cached_health() -> tuple[dict | None, str | None]:
    """3B.1.2: Streamlit reruns the script on every click; cache health for 15 s."""
    return get_backend_health()


with st.sidebar:
    st.title("Graph RAG")
    page = st.radio("Page", ["Chat", "Explore", "Stats"], label_visibility="collapsed")
    st.divider()
    top_k = st.slider("Passages (top_k)", 1, 20, 5, help="Vector hits per question.")
    hops = st.slider("Graph hops", 1, 3, 2, help="How far graph queries walk.")
    st.divider()
    health, health_error = cached_health()
    if health and not health_error:
        st.success(f"API healthy · {health['nodes']} nodes · {health['chunks']} chunks")
    elif health:
        st.warning(f"API degraded: {health.get('checks')}")
    else:
        st.error(health_error or "API unreachable")


def show_facts(facts: list[dict]) -> None:
    for fact in facts:
        evidence = ", ".join(fact["chunks"]) or "no evidence id"
        st.markdown(
            f"**{fact['src']}** ({fact['src_label']}) → `{fact['rel']}` → "
            f"**{fact['dst']}** ({fact['dst_label']})  \n"
            f"<small>evidence: {evidence}</small>",
            unsafe_allow_html=False,
        )


def graph_dot(facts: list[dict]) -> str:
    """3B.6.2: a small drawn subgraph. Graphviz DOT, rendered in the browser by Streamlit."""

    def node(name: str, label: str) -> str:
        short = name if len(name) <= 40 else name[:39] + "…"
        safe = short.replace('"', "'")
        color = LABEL_COLORS.get(label, "#eeeeee")
        return f'"{label}:{safe}" [label="{safe}\\n({label})", fillcolor="{color}"]'

    lines = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontsize=10];']
    for fact in facts:
        src = node(fact["src"], fact["src_label"])
        dst = node(fact["dst"], fact["dst_label"])
        lines += [src, dst]
        a = src.split(" [")[0]
        b = dst.split(" [")[0]
        lines.append(f'{a} -> {b} [label="{fact["rel"]}", fontsize=8];')
    lines.append("}")
    return "\n".join(lines)


def show_answer(result: dict) -> None:
    st.markdown(result["answer"])
    caption = (
        f"route **{result['route']}** ({result['confidence']:.2f}"
        f"{', overridden' if result['route_overridden'] else ''})"
    )
    if result.get("template"):
        caption += f" · template **{result['template']}**"
    caption += f" · {result['latency_ms'].get('total', 0) / 1000:.1f} s"
    st.caption(caption)
    if result.get("redirected"):
        st.info("The papers don't cover this exactly, so the answer suggests a related question.")
    if result.get("citations_ok") is False:  # 3B.3.2
        st.warning("Some citations could not be verified and were removed from the answer.")
    if result["facts"]:
        with st.expander(f"Graph facts ({len(result['facts'])})"):
            show_facts(result["facts"])
            if len(result["facts"]) <= 40:
                st.graphviz_chart(graph_dot(result["facts"]))
    if result["passages"]:
        with st.expander(f"Passages the model saw ({len(result['passages'])})"):
            for p in result["passages"]:  # 3B.3.5: vector hits and graph evidence
                score = f"{p['score']:.3f}" if p["score"] is not None else "graph evidence"
                cited = " · **cited**" if p["chunk_id"] in result["citations"] else ""
                st.markdown(f"`[{p['chunk_id']}]` {score}{cited}")
                st.caption(p["text"] + ("…" if len(p["text"]) >= 300 else ""))


# ---------------------------------------------------------------------------
# 3B.3 Chat
# ---------------------------------------------------------------------------
if page == "Chat":
    st.header("Ask the papers")
    st.caption(
        "Each question is answered on its own: follow-ups like 'and which of those…' "
        "don't see earlier turns."  # 3B.3.4
    )
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                show_answer(message["content"])

    question = st.chat_input("e.g. Which methods improve on RAG?")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Routing, retrieving and answering…"):
                result, error = api_post(
                    "/ask", {"question": question, "top_k": top_k, "hops": hops}
                )
            if error:
                st.error(error)
            else:
                show_answer(result)
                st.session_state.messages.append({"role": "assistant", "content": result})

# ---------------------------------------------------------------------------
# 3B.4 Explore
# ---------------------------------------------------------------------------
elif page == "Explore":
    st.header("Explore")
    search_tab, node_tab = st.tabs(["Vector search", "Node neighbourhood"])

    with search_tab:
        query = st.text_input("Search text", key="search_q")
        col1, col2 = st.columns(2)
        target = col1.radio("Search over", ["chunks", "entities"], horizontal=True)
        label = None
        if target == "entities":
            choice = col2.selectbox(
                "Label", ["any", "Method", "Dataset", "Task", "Metric", "Paper"]
            )
            label = None if choice == "any" else choice
        if query:
            params = {"q": query, "target": target, "top_k": top_k}
            if label:
                params["label"] = label
            body, error = api_get("/search", params)
            if error:
                st.error(error)
            elif target == "chunks":
                for r in body["results"]:
                    st.markdown(f"`[{r['chunk_id']}]` score {r['score']:.3f}")
                    st.caption(r["text"])
            else:
                st.dataframe(body["results"], use_container_width=True)

    with node_tab:
        name = st.text_input("Entity name", placeholder="e.g. Fusion-in-Decoder")
        if name:
            found, error = api_get(f"/entity/{path_part(name)}")
            if error:
                st.error(error)
            else:
                match = found["match"]
                st.markdown(
                    f"**{match['name']}** ({match['label']}) · matched by {match['how']}, "
                    f"score {match['score']:.2f} · degree {found['degree']}"
                )
                if found["alternatives"]:
                    st.caption(
                        "Also close: "
                        + ", ".join(
                            f"{a['name']} ({a['label']}, {a['score']:.2f})"
                            for a in found["alternatives"]
                        )
                    )
                body, error = api_get(
                    f"/graph/{path_part(match['id'])}",
                    {"label": match["label"], "hops": hops},
                )
                if error:
                    st.info(error)
                else:
                    st.graphviz_chart(graph_dot(body["facts"][:40]))
                    with st.expander(f"Facts ({len(body['facts'])})"):
                        show_facts(body["facts"])

# ---------------------------------------------------------------------------
# 3B.5 Stats
# ---------------------------------------------------------------------------
else:
    st.header("Stats")
    body, error = api_get("/stats")
    if error:
        st.error(error)
    else:
        vectors = body["vectors"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Chunks", vectors["chunks"])
        c2.metric("Embedded entities", vectors["entity_vectors"])
        c3.metric("Questions logged", vectors["questions_logged"])
        left, right = st.columns(2)
        left.subheader("Nodes by label")
        left.dataframe(
            [{"label": k, "count": v} for k, v in sorted(body["nodes"].items())],
            use_container_width=True,
            hide_index=True,
        )
        right.subheader("Relationships by type")
        right.dataframe(
            [{"type": k, "count": v} for k, v in sorted(body["relationships"].items())],
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Compare with `loader --verify` (1E.5): Chunk nodes should equal chunks.")
