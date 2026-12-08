import requests
import streamlit as st
import pandas as pd


# ------------------------------
# Page config
# ------------------------------
st.set_page_config(
    page_title="Ticket Classifier & FAQ Retrieval",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------
# Helpers
# ------------------------------
def normalize_base_url(url: str) -> str:
    return url.rstrip("/")


@st.cache_data(show_spinner=False)
def health_check(base_url: str) -> tuple[bool, str]:
    try:
        r = requests.get(base_url, timeout=10)
        r.raise_for_status()
        data = r.json()
        return True, data.get("message", "API is reachable")
    except Exception as e:
        return False, str(e)


def post_json(endpoint: str, payload: dict, timeout: int = 30) -> dict:
    r = requests.post(endpoint, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def render_sources(sources: list[dict]):
    if not sources:
        st.info("No sources returned.")
        return

    df = pd.DataFrame(sources)
    expected_cols = ["rank", "intent", "answer", "score"]
    existing_cols = [c for c in expected_cols if c in df.columns]
    if existing_cols:
        df = df[existing_cols]

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    for source in sources:
        rank = source.get("rank", "-")
        intent = source.get("intent", "-")
        score = source.get("score", "-")
        answer = source.get("answer", "")
        with st.expander(f"Source #{rank} | intent: {intent} | score: {score}"):
            st.write(answer)


# ------------------------------
# Sidebar
# ------------------------------
st.sidebar.title("⚙️ Settings")
api_base_url = st.sidebar.text_input(
    "API base URL",
    value="http://127.0.0.1:8000",
    help="Your FastAPI server base URL, without the endpoint path.",
)
api_base_url = normalize_base_url(api_base_url)

st.sidebar.markdown("---")
st.sidebar.subheader("Connection status")
if st.sidebar.button("Check API"):
    ok, message = health_check(api_base_url)
    if ok:
        st.sidebar.success(message)
    else:
        st.sidebar.error(message)

st.sidebar.markdown("---")
st.sidebar.caption("Endpoints")
st.sidebar.code(f"{api_base_url}/classify\n{api_base_url}/faq\n{api_base_url}/query")


# ------------------------------
# Header
# ------------------------------
st.title("🎫 Ticket Classifier & FAQ Retrieval UI")
st.caption("Streamlit frontend for intent classification, FAQ retrieval, and full mini-RAG query handling.")


# ------------------------------
# Main input
# ------------------------------
with st.form("query_form", clear_on_submit=False):
    user_text = st.text_area(
        "Enter a support ticket / user question",
        height=180,
        placeholder="Example: I cannot reset my password and the link expired.",
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        run_query = st.form_submit_button("Run Query")
    with col2:
        run_classify = st.form_submit_button("Classify Only")
    with col3:
        run_faq = st.form_submit_button("FAQ Search Only")


# ------------------------------
# Logic
# ------------------------------
if "history" not in st.session_state:
    st.session_state.history = []


def handle_response(mode: str, endpoint: str, payload: dict):
    try:
        with st.spinner("Calling API..."):
            result = post_json(endpoint, payload)

        st.session_state.history.insert(0, {"mode": mode, "payload": payload, "result": result})
        return result, None
    except requests.exceptions.HTTPError as e:
        try:
            detail = e.response.json()
        except Exception:
            detail = e.response.text if e.response is not None else str(e)
        return None, f"HTTP error: {detail}"
    except requests.exceptions.RequestException as e:
        return None, f"Request error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


if run_query or run_classify or run_faq:
    if not user_text.strip():
        st.error("Text cannot be empty.")
    else:
        payload = {"text": user_text.strip()}

        if run_query:
            endpoint = f"{api_base_url}/query"
            result, error = handle_response("query", endpoint, payload)

            if error:
                st.error(error)
            else:
                st.subheader("Full Query Result")
                c1, c2, c3 = st.columns(3)
                c1.metric("Intent", result.get("intent", "-"))
                c2.metric("Confidence", f"{result.get('confidence', 0):.4f}")
                c3.metric("Answer type", "Fallback" if result.get("intent") == "fallback" else "Matched FAQ")

                st.markdown("### Answer")
                st.success(result.get("answer", ""))

                st.markdown("### Sources")
                render_sources(result.get("sources", []))

                st.markdown("### Raw JSON")
                st.json(result)

        elif run_classify:
            endpoint = f"{api_base_url}/classify"
            result, error = handle_response("classify", endpoint, payload)

            if error:
                st.error(error)
            else:
                st.subheader("Classification Result")
                c1, c2 = st.columns(2)
                c1.metric("Intent", result.get("intent", "-"))
                c2.metric("Confidence", f"{result.get('confidence', 0):.4f}")
                st.json(result)

        elif run_faq:
            endpoint = f"{api_base_url}/faq"
            result, error = handle_response("faq", endpoint, payload)

            if error:
                st.error(error)
            else:
                st.subheader("FAQ Retrieval Result")
                st.write(f"**Query:** {result.get('query', '')}")
                st.markdown("### Top Sources")
                render_sources(result.get("sources", []))
                st.json(result)


# ------------------------------
# History
# ------------------------------
st.markdown("---")
st.subheader("Recent requests")

if st.session_state.history:
    for item in st.session_state.history[:5]:
        label = item.get("mode", "-").upper()
        with st.expander(f"{label}: {item.get('payload', {}).get('text', '')[:80]}"):
            st.write("**Request**")
            st.json(item.get("payload", {}))
            st.write("**Response**")
            st.json(item.get("result", {}))
else:
    st.info("No requests yet. Submit a query above to see results here.")


# ------------------------------
# Footer
# ------------------------------
st.markdown("---")
st.caption("Built for your FastAPI backend with classifier + retrieval + fallback flow.")
