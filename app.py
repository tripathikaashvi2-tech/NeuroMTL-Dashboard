
import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="NeuroMTL Dashboard",
    layout="wide"
)

RESULTS_DIR = "results"

st.title("NeuroMTL: Multi-task Deep Learning for AD and HD")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Model Performance",
        "Biomarkers",
        "STRING / GNN",
        "Methodology",
        "Prediction Demo"
    ]
)

if page == "Home":
    st.header("Project Overview")
    st.write(
        "This dashboard presents AD and HD classification using ML, DNN, "
        "Transformer, and GNN models."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Best AD Accuracy", "91.95%")

    with col2:
        st.metric("Best HD Accuracy", "81.82%")


elif page == "Model Performance":
    st.header("Model Performance")

    comparison_path = os.path.join(
        RESULTS_DIR,
        "final_model_comparison_with_transformer.csv"
    )

    if os.path.exists(comparison_path):
        comparison_df = pd.read_csv(comparison_path)
        st.subheader("Final Model Comparison")
        st.dataframe(comparison_df, use_container_width=True)
    else:
        st.warning("Model comparison table not found.")

    barplot_path = os.path.join(
        RESULTS_DIR,
        "final_model_comparison_barplot.png"
    )

    if os.path.exists(barplot_path):
        st.subheader("Accuracy Comparison")
        st.image(
            barplot_path,
            caption="Final Model Comparison",
            use_container_width=True
        )
    else:
        st.warning("Model comparison bar plot not found.")

    st.divider()

    st.subheader("ROC Curves")

    col1, col2 = st.columns(2)

    with col1:
        ad_roc = os.path.join(RESULTS_DIR, "AD_ROC_curve.png")
        if os.path.exists(ad_roc):
            st.image(
                ad_roc,
                caption="AD ROC Curve",
                use_container_width=True
            )
        else:
            st.warning("AD ROC curve not found.")

    with col2:
        hd_roc = os.path.join(RESULTS_DIR, "HD_ROC_curve.png")
        if os.path.exists(hd_roc):
            st.image(
                hd_roc,
                caption="HD ROC Curve",
                use_container_width=True
            )
        else:
            st.warning("HD ROC curve not found.")

    st.divider()

    st.subheader("Confusion Matrices")

    col3, col4 = st.columns(2)

    with col3:
        ad_cm = os.path.join(RESULTS_DIR, "AD_confusion_matrix.png")
        if os.path.exists(ad_cm):
            st.image(
                ad_cm,
                caption="AD Confusion Matrix",
                use_container_width=True
            )
        else:
            st.warning("AD confusion matrix not found.")

    with col4:
        hd_cm = os.path.join(RESULTS_DIR, "HD_confusion_matrix.png")
        if os.path.exists(hd_cm):
            st.image(
                hd_cm,
                caption="HD Confusion Matrix",
                use_container_width=True
            )
        else:
            st.warning("HD confusion matrix not found.")

    auc_path = os.path.join(RESULTS_DIR, "AUC_summary.csv")

    if os.path.exists(auc_path):
        st.divider()
        st.subheader("AUC Summary")
        auc_df = pd.read_csv(auc_path)
        st.dataframe(auc_df, use_container_width=True)


elif page == "Biomarkers":
    st.header("Biomarker Discovery")

    ad_file = os.path.join(RESULTS_DIR, "Top20_AD_Biomarkers.csv")
    hd_file = os.path.join(RESULTS_DIR, "Top20_HD_Biomarkers.csv")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Top AD Biomarkers")
        if os.path.exists(ad_file):
            ad_df = pd.read_csv(ad_file)
            st.dataframe(ad_df, use_container_width=True)
        else:
            st.warning("AD biomarker file not found.")

    with col2:
        st.subheader("Top HD Biomarkers")
        if os.path.exists(hd_file):
            hd_df = pd.read_csv(hd_file)
            st.dataframe(hd_df, use_container_width=True)
        else:
            st.warning("HD biomarker file not found.")


elif page == "STRING / GNN":
    st.header("STRING Network and GNN Analysis")

    st.write("""
    STRING protein-protein interaction analysis was performed using shared AD-HD biomarkers.
    The resulting graph was sparse, which explains the weaker performance of GCN and GraphSAGE
    compared with the Multi-task DNN.
    """)

    st.subheader("STRING Network Statistics")

    stats_df = pd.DataFrame({
        "Metric": [
            "Number of Nodes",
            "Number of Edges",
            "Expected Edges",
            "Average Node Degree",
            "PPI Enrichment p-value"
        ],
        "Value": [
            19,
            1,
            1,
            0.105,
            0.566
        ]
    })

    st.dataframe(stats_df, use_container_width=True)

    string_img = os.path.join(RESULTS_DIR, "STRING_network.png")

    st.subheader("STRING Protein Interaction Network")

    if os.path.exists(string_img):
        st.image(
            string_img,
            caption="STRING Network of Shared AD-HD Biomarkers",
            use_container_width=True
        )
    else:
        st.warning("STRING_network.png not found in results folder.")

    st.subheader("GNN Interpretation")

    st.info("""
    GCN and GraphSAGE were implemented using STRING-derived edges. However,
    the network contained only one observed interaction among 19 nodes.
    This limited message passing and reduced graph-learning performance.
    """)


elif page == "Methodology":
    st.header("Project Methodology")

    st.subheader("Pipeline Overview")

    st.code("""
Gene Expression Datasets
        ↓
Preprocessing
        ↓
Gene Symbol Mapping
        ↓
Common Gene Space
        ↓
Feature Scaling
        ↓
Classical ML Baseline
        ↓
Autoencoder / Multi-task DNN / Transformer
        ↓
Biomarker Discovery
        ↓
STRING PPI Network
        ↓
GCN / GraphSAGE
        ↓
Final Model Comparison
    """)

    st.subheader("Models Implemented")

    model_table = pd.DataFrame({
        "Model": [
            "Random Forest",
            "Autoencoder",
            "Multi-task DNN",
            "Transformer MTL",
            "GCN",
            "GraphSAGE"
        ],
        "Purpose": [
            "Classical baseline model",
            "Deep feature extraction",
            "Joint AD and HD classification",
            "Self-attention-based gene representation learning",
            "Graph-based learning using STRING network",
            "Neighbor-aggregation graph learning"
        ]
    })

    st.dataframe(model_table, use_container_width=True)

    st.subheader("Final Conclusion")

    st.success("""
    The Multi-task DNN achieved the best performance, reaching 91.95% AD accuracy
    and 81.82% HD accuracy. Transformer and GNN models were successfully implemented
    and evaluated, but underperformed due to limited sample size and sparse STRING
    graph connectivity.
    """)


elif page == "Prediction Demo":
    st.header("Real Gene-expression Prediction Demo")

    st.write("""
    Upload a processed gene-expression CSV file with the same gene columns used during model training.
    The model will output AD and HD probabilities.
    """)

    uploaded_file = st.file_uploader(
        "Upload processed gene-expression CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        import numpy as np
        import tensorflow as tf

        model_path = "models/validated_MTL_DNN_AD_HD.keras"
        gene_path = "multitask/AD_X_multitask.csv"

        model = tf.keras.models.load_model(model_path)

        train_X = pd.read_csv(gene_path, index_col=0)
        gene_order = train_X.columns.tolist()

        sample_df = pd.read_csv(uploaded_file, index_col=0)

        st.subheader("Uploaded File Preview")
        st.dataframe(sample_df.head(), use_container_width=True)

        missing_genes = [g for g in gene_order if g not in sample_df.columns]

        if len(missing_genes) > 0:
            st.error(f"Uploaded file is missing {len(missing_genes)} required genes.")
            st.write("First missing genes:", missing_genes[:20])
        else:
            sample_df = sample_df[gene_order]
            sample_np = np.nan_to_num(sample_df.values.astype("float32"))

            ad_prob, hd_prob = model.predict(sample_np)

            ad_score = float(ad_prob[0][0])
            hd_score = float(hd_prob[0][0])

            st.subheader("Prediction Output")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("AD Probability", f"{ad_score:.3f}")
                if ad_score >= 0.5:
                    st.success("Predicted AD Status: Positive")
                else:
                    st.info("Predicted AD Status: Negative")

            with col2:
                st.metric("HD Probability", f"{hd_score:.3f}")
                if hd_score >= 0.5:
                    st.success("Predicted HD Status: Positive")
                else:
                    st.info("Predicted HD Status: Negative")

    else:
        st.warning("Upload sample_gene_expression_input.csv to test real prediction.")
