"""
محرك بحث ذكي متكامل - AI Search Engine
يجمع بين الزاحف الآلي والبحث الدلالي بالذكاء الاصطناعي
"""

import re
import time
import uuid
from urllib.parse import urldefrag, urljoin, urlparse

import chromadb
import requests
import streamlit as st
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

# ==========================================
# إعداد الصفحة
# ==========================================
st.set_page_config(
    page_title="محرك البحث الذكي",
    page_icon="🔍",
    layout="wide",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
}


# ==========================================
# تهيئة الموارد (Cache لتسريع التحميل)
# ==========================================
@st.cache_resource
def load_models():
    """تحميل نموذج الذكاء الاصطناعي وقاعدة البيانات"""
    with st.spinner("جاري تحميل نموذج الذكاء الاصطناعي..."):
        # نموذج متعدد اللغات: يفهم العربية والإنجليزية معاً
        model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    client = chromadb.Client()
    collection = client.get_or_create_collection(name="search_engine_db")

    return model, client, collection


# ==========================================
# دالة الزاحف الذكي
# ==========================================
def smart_crawler(url, max_pages=5):
    """
    زاحف ذكي يتتبع الروابط الداخلية ويجمع المحتوى
    """
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    visited = set()
    to_visit = [url]
    all_texts = []

    base_domain = urlparse(url).netloc

    progress_bar = st.progress(0)
    status_text = st.empty()

    for page_num in range(max_pages):
        if not to_visit:
            break

        current_url = to_visit.pop(0)

        if current_url in visited:
            continue

        visited.add(current_url)

        try:
            status_text.text(
                f"جاري فحص الصفحة {page_num + 1}/{max_pages}: {current_url[:50]}..."
            )

            response = requests.get(current_url, headers=HEADERS, timeout=10)
            response.raise_for_status()
            response.encoding = response.apparent_encoding or "utf-8"
            soup = BeautifulSoup(response.text, "html.parser")

            # استخراج النصوص المفيدة
            text_elements = soup.find_all(["p", "h1", "h2", "h3", "article"])
            page_text = "\n".join(elem.get_text() for elem in text_elements)

            # تنظيف النص
            clean_text = re.sub(r"\s+", " ", page_text).strip()

            title = ""
            if soup.title:
                title = soup.title.get_text(strip=True)

            if len(clean_text) > 100:  # تجاهل الصفحات الفارغة
                all_texts.append(
                    {
                        "url": current_url,
                        "text": clean_text,
                        "title": title or "بدون عنوان",
                    }
                )

            # جمع الروابط الداخلية
            for link in soup.find_all("a", href=True):
                full_url, _ = urldefrag(urljoin(current_url, link["href"]))
                parsed = urlparse(full_url)

                # فقط الروابط الداخلية من نفس النطاق
                if (
                    parsed.scheme in ("http", "https")
                    and parsed.netloc == base_domain
                    and full_url not in visited
                    and full_url not in to_visit
                ):
                    to_visit.append(full_url)

            progress_bar.progress((page_num + 1) / max_pages)
            time.sleep(0.5)  # تأخير قصير لتجنب الضغط على الخادم

        except Exception as e:
            st.warning(f"خطأ في {current_url}: {str(e)[:50]}")
            continue

    progress_bar.progress(1.0)
    status_text.text(f"✅ اكتمل الزحف! تم جمع {len(all_texts)} صفحة")
    return all_texts


# ==========================================
# دالة الفهرسة
# ==========================================
def index_documents(pages_data, model, collection):
    """فهرسة المستندات في قاعدة البيانات"""

    if not pages_data:
        st.warning("لا توجد بيانات للفهرسة")
        return

    documents = []
    metadatas = []
    ids = []

    for page in pages_data:
        # تقسيم النص إلى قطع صغيرة مع تداخل بسيط حتى لا ينقطع المعنى
        text = page["text"]
        chunks = [text[i : i + 1000] for i in range(0, len(text), 800)]

        for chunk in chunks:
            if len(chunk.strip()) > 50:
                documents.append(chunk)
                metadatas.append(
                    {
                        "source": page["url"],
                        "title": (page["title"] or "بدون عنوان")[:100],
                    }
                )
                # معرّف فريد حتى لا يتعارض مع فهرسة سابقة
                ids.append(f"doc_{uuid.uuid4().hex}")

    if not documents:
        st.warning("لا توجد نصوص كافية للفهرسة")
        return

    # إنشاء المتجهات
    with st.spinner(f"جاري إنشاء المتجهات لـ {len(documents)} قطعة نصية..."):
        embeddings = model.encode(documents).tolist()

    # حفظ في قاعدة البيانات
    collection.add(
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
        ids=ids,
    )

    st.success(f"✅ تم فهرسة {len(documents)} قطعة نصية من {len(pages_data)} صفحة")


# ==========================================
# دالة البحث الذكي
# ==========================================
def semantic_search(query, model, collection, top_k=5):
    """البحث الدلالي عن المعنى"""

    empty = {"documents": [[]], "metadatas": [[]]}
    count = collection.count()
    if count == 0:
        return empty

    # تحويل السؤال إلى متجه
    query_embedding = model.encode(query).tolist()

    # البحث (لا نطلب نتائج أكثر مما هو مفهرس)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
    )

    return results


# ==========================================
# الواجهة الرئيسية
# ==========================================
def main():
    st.title("🔍 محرك البحث الذكي")
    st.markdown("### محرك بحث يفهم المعنى وليس فقط الكلمات")

    # تحميل النماذج
    model, client, collection = load_models()

    # ==========================================
    # الشريط الجانبي - إعدادات الزاحف
    # ==========================================
    st.sidebar.header("⚙️ إعدادات الزاحف")

    url_input = st.sidebar.text_input(
        "أدخل رابط الموقع:",
        value="https://ar.wikipedia.org/wiki/الذكاء_الاصطناعي",
    )

    max_pages = st.sidebar.slider(
        "عدد الصفحات للفحص:",
        min_value=1,
        max_value=20,
        value=5,
    )

    if st.sidebar.button("🕷️ بدء الزحف والفهرسة"):
        if not url_input.strip():
            st.sidebar.error("الرجاء إدخال رابط الموقع أولاً")
        else:
            with st.spinner("جاري الزحف..."):
                pages_data = smart_crawler(url_input.strip(), max_pages)

                if pages_data:
                    index_documents(pages_data, model, collection)
                    st.session_state["crawled"] = True
                else:
                    st.error("لم يتم العثور على محتوى")

    # ==========================================
    # المنطقة الرئيسية - البحث
    # ==========================================
    st.markdown("---")

    col1, col2 = st.columns([3, 1])

    with col1:
        search_query = st.text_input(
            "🔎 ابحث عن أي شيء:",
            placeholder="اكتب سؤالك هنا... (مثال: ما هي تطبيقات الذكاء الاصطناعي؟)",
        )

    with col2:
        top_k = st.selectbox("عدد النتائج:", [3, 5, 10], index=1)

    if st.button("بحث", type="primary"):
        if search_query.strip():
            if collection.count() == 0:
                st.warning("لا توجد نتائج. تأكد من أنك قمت بفهرسة موقع أولاً.")
            else:
                with st.spinner("جاري البحث..."):
                    results = semantic_search(
                        search_query.strip(), model, collection, top_k
                    )

                    if results["documents"] and results["documents"][0]:
                        st.markdown(
                            f"### 📊 تم العثور على {len(results['documents'][0])} نتيجة"
                        )

                        for i, (doc, metadata) in enumerate(
                            zip(results["documents"][0], results["metadatas"][0])
                        ):
                            with st.expander(
                                f"📄 النتيجة {i + 1}: {metadata['title']}"
                            ):
                                st.markdown(
                                    f"**المصدر:** [{metadata['source']}]"
                                    f"({metadata['source']})"
                                )
                                st.markdown("---")
                                st.write(doc)
                    else:
                        st.warning("لم يتم العثور على نتائج.")
        else:
            st.warning("الرجاء إدخال نص للبحث")

    # ==========================================
    # معلومات قاعدة البيانات
    # ==========================================
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("عدد المستندات المفهرسة", collection.count())

    with col2:
        if st.session_state.get("crawled"):
            st.success("✅ جاهز للبحث")
        else:
            st.info("⏳ في انتظار الفهرسة")

    with col3:
        if st.button("🗑️ مسح قاعدة البيانات"):
            client.delete_collection("search_engine_db")
            st.session_state["crawled"] = False
            # إعادة تحميل الموارد حتى تُنشأ مجموعة جديدة فارغة
            load_models.clear()
            st.rerun()


# ==========================================
# تشغيل التطبيق
# ==========================================
if __name__ == "__main__":
    main()
