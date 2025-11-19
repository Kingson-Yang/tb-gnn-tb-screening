import io
import pandas as pd
import streamlit as st

from predict_smiles import predict  # your function

st.set_page_config(
    page_title="TB GNN – Compound Scoring",
    layout="wide",
)

st.title("TB GNN – Compound Scoring Prototype")

st.markdown(
    "Paste SMILES, click **Run Scoring**, and see predicted probability of activity."
)

col_left, col_right = st.columns([1.2, 2], gap="large")

with col_left:
    st.subheader("Input SMILES")

    example_smiles = [
        "CCOc1ccc2nc(S(N)(=O)=O)sc2c1",
        "CC(C)Oc1ccc(CC(=O)O)cc1",
        "C1=CC=C(C=C1)C(=O)O",
    ]

    text_default = "\n".join(example_smiles)

    smiles_text = st.text_area(
        "Bulk paste (one SMILES per line)",
        value=text_default,
        height=200,
        placeholder="Paste SMILES here, one per line",
    )

    uploaded_file = st.file_uploader(
        "Or upload a .txt/.csv file (one SMILES per line or first column)",
        type=["txt", "csv"],
    )

    smiles_list = []

    if smiles_text.strip():
        for line in smiles_text.splitlines():
            line = line.strip()
            if line:
                smiles_list.append(line)

    if uploaded_file is not None:
        content = uploaded_file.read().decode("utf-8", errors="ignore")
        try:
            df_file = pd.read_csv(io.StringIO(content))
            first_col = df_file.columns[0]
            smiles_from_file = (
                df_file[first_col].astype(str).str.strip().tolist()
            )
        except Exception:
            smiles_from_file = [
                ln.strip()
                for ln in content.splitlines()
                if ln.strip()
            ]
        smiles_list.extend(smiles_from_file)

    smiles_list = sorted(set(smiles_list))

    st.write(f"**SMILES in queue:** {len(smiles_list)}")

    run_button = st.button("Run Scoring", type="primary", disabled=len(smiles_list) == 0)

with col_right:
    st.subheader("Results")

    if run_button:
        with st.spinner("Running model..."):
            probs, labels, thr = predict(smiles_list)

        df = pd.DataFrame(
            {
                "smiles": smiles_list,
                "P(active)": probs,
                "label": labels,
            }
        )

        st.markdown(
            f"- **Decision threshold**: `{thr:.2f}` (prob ≥ threshold = active)\n"
            f"- **Predicted actives**: {df['label'].value_counts().get('active', 0)}"
            f" / {len(df)}"
        )

        st.dataframe(
            df.style.format({"P(active)": "{:.3f}"}),
            use_container_width=True,
        )

        csv_buf = io.StringIO()
        df.to_csv(csv_buf, index=False)
        st.download_button(
            label="Download CSV",
            data=csv_buf.getvalue(),
            file_name="tb_gnn_predictions.csv",
            mime="text/csv",
        )
    else:
        st.info("Paste SMILES on the left and click **Run Scoring** to see results.")
