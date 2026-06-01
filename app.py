import streamlit as st
import sys
import os
from pathlib import Path
import pandas as pd

# Get absolute path to project root (where this script is)
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT / 'src/retrieval'))
sys.path.insert(0, str(PROJECT_ROOT / 'src/reranking'))
sys.path.insert(0, str(PROJECT_ROOT / 'src/classification'))

# Change to project root for data/model loading
os.chdir(PROJECT_ROOT)

from retrieve import search
from cross_encoder import rerank
from predict import predict_batch

st.set_page_config(
    page_title="ESCI Product Search",
    layout="wide",
    page_icon=None
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 0.5em;
    }
    .label-exact { color: #2ecc71; font-weight: bold; }
    .label-substitute { color: #f39c12; font-weight: bold; }
    .label-complement { color: #3498db; font-weight: bold; }
    .label-irrelevant { color: #e74c3c; font-weight: bold; }
    .metric-card {
        padding: 1.5em;
        background: #f0f2f6;
        border-radius: 8px;
        text-align: center;
    }
    .score-display {
        font-size: 1.3em;
        font-weight: bold;
        padding: 0.5em;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">ESCI Product Search System</div>', unsafe_allow_html=True)
st.markdown("**Find products by relevance:** Search for any product and see how well results match your query")

LABEL_INFO = {
    "E": ("Exact", "#2ecc71", "Exact match for the query"),
    "S": ("Substitute", "#f39c12", "Can be used as a replacement"),
    "C": ("Complement", "#3498db", "Works well with the query product"),
    "I": ("Irrelevant", "#e74c3c", "Not related to the query")
}

# Sidebar settings
with st.sidebar:
    st.header("Configuration")
    top_faiss = st.slider("FAISS Candidates", 50, 200, 100, 10,
                         help="Number of initial candidates from FAISS search")
    top_rerank = st.slider("Final Results", 5, 50, 20, 5,
                          help="Number of results after reranking")

    st.divider()
    st.markdown("### Pipeline")
    st.markdown("""
    **Stage 1:** FAISS Retrieval
    - Fast embedding-based search
    - Returns top-K candidates

    **Stage 2:** Cross-Encoder Reranking
    - Precise relevance scoring
    - Refines top results

    **Stage 3:** BERT Classification
    - Classifies each result
    - Labels: E, S, C, I
    """)
    st.divider()
    st.markdown("**Dataset:** Amazon ESCI (1.8M queries × 480K products)")

# Search input
query = st.text_input(
    "Search Query",
    placeholder="e.g., gaming mouse, coffee maker, laptop bag...",
    key="search_input"
)

if query:
    try:
        # Stage 1: FAISS retrieval
        with st.spinner("Searching... (Stage 1/3: FAISS Retrieval)"):
            candidates = search(query, top_k=top_faiss)

        # Stage 2: Cross-Encoder reranking
        with st.spinner("Reranking... (Stage 2/3: Cross-Encoder)"):
            reranked = rerank(query, candidates, top_k=top_rerank)

        # Stage 3: ESCI classification
        with st.spinner("Classifying... (Stage 3/3: BERT)"):
            labels = predict_batch(query, reranked['product_title'].tolist())
            reranked['esci_label'] = labels

        # Display results
        st.markdown(f"### Results for: **{query}**")

        # Summary metrics in columns
        col1, col2, col3, col4 = st.columns(4)
        counts = reranked['esci_label'].value_counts()

        metrics_data = [
            (col1, "E", "Exact"),
            (col2, "S", "Substitute"),
            (col3, "C", "Complement"),
            (col4, "I", "Irrelevant")
        ]

        for col, label, name in metrics_data:
            count = int(counts.get(label, 0))
            color = LABEL_INFO[label][1]
            with col:
                st.markdown(f"""
                <div style="background: {color}20; padding: 1em; border-radius: 8px; text-align: center;">
                    <div style="font-size: 2em; font-weight: bold; color: {color};">{count}</div>
                    <div style="font-size: 0.9em; color: #555;">{name}</div>
                </div>
                """, unsafe_allow_html=True)

        st.divider()

        # Additional metrics
        col_metrics = st.columns(3)
        with col_metrics[0]:
            st.metric("Total Results", len(reranked))
        with col_metrics[1]:
            avg_score = reranked['rerank_score'].mean()
            st.metric("Avg Score", f"{avg_score:.3f}")
        with col_metrics[2]:
            max_score = reranked['rerank_score'].max()
            st.metric("Best Score", f"{max_score:.3f}")

        st.divider()

        # Results list
        st.markdown(f"### Top {len(reranked)} Results")

        for idx, (_, row) in enumerate(reranked.iterrows(), 1):
            label = row['esci_label']
            name, color, description = LABEL_INFO[label]
            score = row['rerank_score']

            # Create a card-style result
            st.markdown(f"""
            <div style="background: #f8f9fa; padding: 1.2em; border-radius: 8px; margin-bottom: 1em; border-left: 4px solid {color};">
                <div style="display: flex; justify-content: space-between; align-items: start;">
                    <div style="flex: 1;">
                        <div style="font-size: 1.1em; font-weight: bold; margin-bottom: 0.5em;">
                            {idx}. {row['product_title']}
                        </div>
                        <div style="font-size: 0.9em; color: #666;">
                            {description}
                        </div>
                    </div>
                    <div style="text-align: right; padding-left: 1em;">
                        <div style="font-size: 1.3em; font-weight: bold; color: {color};">
                            {label}
                        </div>
                        <div style="font-size: 0.85em; color: #999;">
                            Score: {score:.3f}
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Ensure all pipeline steps completed successfully")

else:
    st.info("Enter a search query to find products")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### Example Queries
        - gaming mouse
        - coffee maker
        - laptop bag
        - wireless headphones
        - phone charger
        """)

    with col2:
        st.markdown("""
        ### How It Works
        1. Your query is embedded
        2. FAISS finds similar products
        3. Cross-Encoder ranks them
        4. BERT classifies relevance
        """)

