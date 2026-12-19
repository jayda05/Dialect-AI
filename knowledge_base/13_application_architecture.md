# Application Architecture | تصميم التطبيق

## Frontend

Dialect AI uses Streamlit for its web interface.

Plotly displays interactive evaluation charts.

The application provides dialogue generation,
model comparison, evaluation dashboards,
dialect analysis and computational analysis.

## Backend

The unified inference engine manages three
independent model inference modules.

It supports CPU and CUDA GPU execution.

Lazy loading allows the active model to be loaded
on demand and unloaded when switching models.

The application runs inference using local weights.

## Knowledge assistant

The documentation assistant is designed to retrieve
relevant evidence from local project documents.

Word and character TF-IDF provide complementary
lexical retrieval signals.

Retrieved evidence should be shown with citations.

A separate validated generation stage would be
required for full generative RAG.

## تصميم التطبيق

تم استخدام Streamlit لبناء واجهة المستخدم.

يتم تشغيل النماذج الثلاثة من خلال
Unified Inference Engine.

يتم تحميل النموذج عند الحاجة لتقليل
استهلاك ذاكرة GPU.

يعتمد مساعد التوثيق على استرجاع المعلومات
من ملفات المشروع المحلية.

## Sources

app.py
src/inference_engine.py
