import os
import streamlit as st
from langchain_upstage import ChatUpstage, UpstageEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

os.environ["UPSTAGE_API_KEY"] = st.secrets.get("UPSTAGE_API_KEY", "")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FAQ_PATH = os.path.join(SCRIPT_DIR, "faq_document.txt")

EXAMPLE_QUESTIONS = [
    "카드를 분실했어요. 어떻게 해야 하나요?",
    "대출 중도상환 수수료는 얼마인가요?",
    "해외 송금은 어떻게 하나요?",
]

SYSTEM_PROMPT = """\
당신은 금융회사 고객센터 FAQ 챗봇입니다.
아래 참고 문서를 바탕으로 고객의 질문에 친절하고 정확하게 답변해 주세요.
참고 문서에 관련 내용이 없는 경우, "해당 질문에 대한 정보를 찾을 수 없습니다. \
고객센터(1588-XXXX)로 문의해 주시기 바랍니다."라고 안내해 주세요.

참고 문서:
{context}

고객 질문: {question}"""


def parse_faq(filepath: str) -> list[Document]:
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    documents: list[Document] = []
    current_category = ""
    current_q = ""

    for line in content.split("\n"):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            current_category = stripped[1:-1]
        elif stripped.startswith("Q:"):
            current_q = stripped[2:].strip()
        elif stripped.startswith("A:"):
            current_a = stripped[2:].strip()
            documents.append(
                Document(
                    page_content=f"질문: {current_q}\n답변: {current_a}",
                    metadata={"category": current_category, "question": current_q},
                )
            )

    return documents


@st.cache_resource
def init_vectorstore():
    embeddings = UpstageEmbeddings(model="embedding-query")
    docs = parse_faq(FAQ_PATH)
    return Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name="faq",
    )


@st.cache_resource
def init_llm():
    return ChatUpstage(model="solar-pro3")


def format_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def ask(vectorstore, llm, question: str) -> tuple[str, list[Document]]:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    retrieved_docs = retriever.invoke(question)

    prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": format_docs(retrieved_docs),
        "question": question,
    })
    return answer, retrieved_docs


# ── Streamlit UI ──────────────────────────────────────────────

st.set_page_config(
    page_title="금융 FAQ 챗봇",
    page_icon="🏦",
    layout="centered",
)

st.title("🏦 금융회사 고객센터 FAQ 챗봇")
st.caption("금융 관련 궁금한 점을 자유롭게 질문해 주세요.")

st.markdown("**💡 이런 질문을 해보세요**")
cols = st.columns(3)
for idx, q in enumerate(EXAMPLE_QUESTIONS):
    if cols[idx].button(q, key=f"ex_{idx}", use_container_width=True):
        st.session_state.pending = q

st.divider()

try:
    vectorstore = init_vectorstore()
    llm = init_llm()
except Exception as e:
    st.error(f"초기화 중 오류가 발생했습니다: {e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("📄 참고한 FAQ 원문 보기"):
                for i, src in enumerate(msg["sources"], 1):
                    cat = src.get("category", "")
                    st.markdown(f"**[{cat}] 검색 결과 {i}**")
                    st.info(src["text"])

query = st.chat_input("질문을 입력하세요...")
if "pending" in st.session_state:
    query = st.session_state.pop("pending")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("답변을 생성하고 있습니다..."):
            try:
                answer, retrieved_docs = ask(vectorstore, llm, query)
                sources = [
                    {"text": doc.page_content, "category": doc.metadata.get("category", "")}
                    for doc in retrieved_docs
                ]
            except Exception as e:
                answer = f"⚠️ 답변 생성 중 오류가 발생했습니다: {e}"
                sources = []
        st.markdown(answer)
        if sources:
            with st.expander("📄 참고한 FAQ 원문 보기"):
                for i, src in enumerate(sources, 1):
                    st.markdown(f"**[{src['category']}] 검색 결과 {i}**")
                    st.info(src["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
