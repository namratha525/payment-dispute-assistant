"""Streamlit page: python -m streamlit run app.py"""
import streamlit as st

from dispute_assistant.answer import answer, llm_configured
from dispute_assistant.retrieval import Retriever

EXAMPLES = [
    "My debit card was stolen and I told my bank the next day. What is the most I can lose?",
    "Do I have to pay the disputed amount on my credit card while the dispute is open?",
    "Can I cancel an international money transfer after I've paid for it?",
    "How do I get a refund for a failed UPI payment in India?",
]
METHOD_NAMES = {"embeddings": "Embeddings (best in tests)", "hybrid": "Hybrid", "keyword": "Keyword"}


@st.cache_resource(show_spinner="Loading the policies. The first run takes about a minute...")
def get_retriever():
    return Retriever()


def plain(text):
    """Stop Streamlit from reading dollar amounts as LaTeX."""
    return text.replace("$", "\\$").replace("\n", "  \n")


def show_section(chunk, expanded=False):
    with st.expander(chunk.cite, expanded=expanded):
        st.caption(plain(chunk.title))
        st.markdown(plain(chunk.text))
        st.markdown(f"[Open the current version]({chunk.url})")


st.set_page_config(page_title="Payment dispute assistant", page_icon="💳")
st.title("Payment dispute assistant")
st.write("Answers come only from US Regulation E (debit cards, transfers, prepaid) and Regulation Z "
         "(credit cards), with the source shown. If the rules don't cover it, it says so.")

with st.sidebar:
    method = st.radio("Search method", list(METHOD_NAMES), format_func=METHOD_NAMES.get)
    k = st.slider("Sections to read", 3, 8, 5)
    st.caption("Policy text is a 2018 snapshot. General information, not legal advice.")

example = st.selectbox("Try an example", EXAMPLES, index=None, placeholder="Pick an example question")
typed = st.chat_input("Ask about a payment dispute")
question = (typed or example or "").strip()

if question:
    st.subheader(plain(question))
    chunks = get_retriever().search(question, k, method)
    if not llm_configured():
        st.info("Search-only mode: these are the closest sections, not an answer. "
                "Add an LLM key to .env to get written answers and refusals.")
        for i, chunk in enumerate(chunks):
            show_section(chunk, expanded=i == 0)
    else:
        try:
            with st.spinner("Reading the policies..."):
                result = answer(question, chunks)
        except Exception as error:  # provider errors vary; show them instead of a blank page
            st.error(f"The LLM request failed: {type(error).__name__}. Check your key, model name and quota.")
            st.stop()
        if result.refused:
            st.warning(result.text)
        else:
            st.success(plain(result.text))
            st.markdown("**Sources**")
            for chunk in result.citations:
                show_section(chunk)
