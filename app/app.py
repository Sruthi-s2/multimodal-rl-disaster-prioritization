import sys
from pathlib import Path

# Ensure project root is on the path so 'llm', 'rl', 'finetune' are importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import time

st.set_page_config(
    page_title="Disaster Priority AI",
    page_icon="🛰️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading AI pipeline...")
def load_pipeline():
    from llm.pipeline import InferencePipeline
    return InferencePipeline()


@st.cache_resource(show_spinner="Loading HITL retrainer...")
def load_retrainer():
    from rl.hitl_retrainer import HITLRetrainer
    return HITLRetrainer()


def priority_badge(priority: str) -> str:
    colors = {
        "high": "#d32f2f",
        "medium": "#f57c00",
        "low": "#388e3c",
        "request_more_info": "#1565c0",
    }
    color = colors.get(priority, "#555")
    label = priority.replace("_", " ").upper()
    return f'<span style="background:{color};color:white;padding:4px 12px;border-radius:8px;font-weight:bold">{label}</span>'


def main():
    st.title("Adaptive Disaster Prioritization System")
    st.markdown("*Multimodal RL · ResNet18 + Sentence Transformer + PPO · Ollama LLM Explanations*")

    tab_predict, tab_batch, tab_hitl, tab_retrain, tab_metrics = st.tabs([
        "Single Prediction", "Batch Ranking", "Human Corrections", "Live Retrain", "Accuracy"
    ])

    with tab_predict:
        _tab_single_prediction()

    with tab_batch:
        _tab_batch_ranking()

    with tab_hitl:
        _tab_human_corrections()

    with tab_retrain:
        _tab_live_retrain()

    with tab_metrics:
        diagnostic_table()


def _tab_single_prediction():
    st.header("Single Disaster Scene Analysis")

    col_in, col_out = st.columns([1, 1])

    with col_in:
        uploaded = st.file_uploader("Upload satellite image", type=["png", "jpg", "jpeg"])
        text_input = st.text_area(
            "Disaster incident report",
            placeholder="Describe the disaster event, location, and observations...",
            height=150,
        )
        run = st.button("Analyze", type="primary")

    with col_out:
        if run and uploaded and text_input.strip():
            image = Image.open(uploaded)
            st.image(image, caption="Uploaded satellite image", use_container_width=True)

            with st.spinner("Running multimodal analysis..."):
                try:
                    pipeline = load_pipeline()
                    result = pipeline.predict(image, text_input)
                except Exception as e:
                    st.error(f"Pipeline error: {e}")
                    return

            st.markdown(f"### Priority: {priority_badge(result['priority'])}", unsafe_allow_html=True)
            st.metric("Confidence", f"{result['confidence']:.1%}")

            if result.get("explanation"):
                exp = result["explanation"]
                st.subheader("AI Rationale")
                rationale = exp.get("rationale", "")
                if rationale:
                    st.info(rationale)
                if exp.get("key_factors"):
                    st.write("**Key Factors:**", " · ".join(exp["key_factors"]))
                if exp.get("recommended_actions"):
                    st.write("**Recommended Actions:**")
                    for act in exp["recommended_actions"]:
                        st.write(f"  • {act}")

            if "prediction_state" not in st.session_state:
                st.session_state.prediction_state = None
            try:
                state = load_pipeline().get_fused_state(image, text_input)
                st.session_state.prediction_state = state
                st.session_state.prediction_priority = result["priority"]
            except Exception:
                pass
        elif run:
            st.warning("Please upload an image and provide a disaster report.")


def _tab_batch_ranking():
    st.header("Batch Disaster Scene Ranking")
    st.info("Upload multiple images and corresponding reports to rank by priority.")

    n = st.number_input("Number of scenes to rank", min_value=2, max_value=20, value=3)

    scenes = []
    for i in range(int(n)):
        with st.expander(f"Scene {i+1}", expanded=(i < 3)):
            c1, c2 = st.columns(2)
            with c1:
                img_files = st.file_uploader(f"Images for Scene {i+1}", type=["png", "jpg", "jpeg"], key=f"img_{i}", accept_multiple_files=True)
            with c2:
                text = st.text_area(f"Report {i+1}", key=f"txt_{i}", height=100)
            # If multiple images are uploaded, create a scene for each image with the same report
            if img_files and text.strip():
                for idx, img_file in enumerate(img_files):
                    scenes.append({"id": f"Scene {i+1}-{idx+1}", "image": Image.open(img_file), "text": text})

    if st.button("Rank All Scenes", type="primary") and scenes:
        with st.spinner(f"Analyzing {len(scenes)} images..."):
            pipeline = load_pipeline()
            results = pipeline.predict_batch(scenes)

        # Group results by logical scene (Scene 1, Scene 2, ...)
        import collections
        grouped = collections.defaultdict(list)
        for r in results:
            # Scene id is like 'Scene 1-2', so split on '-' and take the first part
            scene_base = r["id"].split("-")[0]
            grouped[scene_base].append(r)

        # Aggregate: majority priority, average confidence
        def majority(lst):
            return max(set(lst), key=lst.count)

        rows = []
        agg_results = []
        for idx, (scene, items) in enumerate(grouped.items(), 1):
            priorities = [x["priority"] for x in items]
            confidences = [float(x["confidence"]) for x in items]
            maj_priority = majority(priorities)
            avg_conf = sum(confidences) / len(confidences)
            rows.append({
                "Rank": idx,
                "Scene": scene,
                "Priority": maj_priority.replace("_", " "),
                "Confidence": f"{avg_conf:.1%}",
            })
            agg_results.append({
                "id": scene,
                "priority": maj_priority,
                "confidence": avg_conf,
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

        priority_order = {"high": 1, "medium": 2, "low": 3, "request_more_info": 4}
        colors = {"high": "#d32f2f", "medium": "#f57c00", "low": "#388e3c", "request_more_info": "#1565c0"}

        fig = go.Figure()
        for r in agg_results:
            conf = float(r["confidence"])
            fig.add_bar(
                x=[r["id"]],
                y=[conf],
                name=r["priority"],
                marker_color=colors.get(r["priority"], "#888"),
                text=[f"{r['priority'].replace('_', ' ').upper()}\n{conf*100:.1f}%"],
                textposition="inside",
            )
        fig.update_layout(
            title="Scene Priority Overview",
            showlegend=False,
            barmode="stack",
            yaxis=dict(title="Confidence", range=[0, 1], tickformat=".0%")
        )
        st.plotly_chart(fig, use_container_width=True)


def _tab_human_corrections():
    st.header("Human-in-the-Loop Corrections")
    st.markdown("Override AI predictions to queue corrections for the next retrain round.")

    if st.session_state.get("prediction_state") is None:
        st.info("Run a single prediction first to enable corrections.")
        return

    current_priority = st.session_state.get("prediction_priority", "unknown")
    st.write(f"Current AI prediction: {priority_badge(current_priority)}", unsafe_allow_html=True)

    from finetune.settings import PRIORITY_LABELS
    correction = st.selectbox("Correct priority label", PRIORITY_LABELS)

    if st.button("Submit Correction"):
        if "corrections" not in st.session_state:
            st.session_state.corrections = []
        st.session_state.corrections.append({
            "state": st.session_state.prediction_state,
            "label": correction,
        })
        st.success(f"Correction queued: {correction} (total queued: {len(st.session_state.corrections)})")

    if st.session_state.get("corrections"):
        st.metric("Queued Corrections", len(st.session_state.corrections))


def _tab_live_retrain():
    st.header("Live Retraining")
    st.markdown("Apply queued human corrections and trigger a PPO update round.")

    corrections = st.session_state.get("corrections", [])
    st.metric("Pending Corrections", len(corrections))

    if not corrections:
        st.info("No corrections queued. Submit corrections in the Human Corrections tab.")
        return

    from finetune.settings import PPO_RETRAIN_TIMESTEPS
    timesteps = st.slider("Retrain timesteps", 500, 5000, PPO_RETRAIN_TIMESTEPS, step=500)

    if st.button("Run Retrain Round", type="primary"):
        retrainer = load_retrainer()

        with st.spinner("Applying corrections..."):
            for c in corrections:
                retrainer.add_correction(c["state"], c["label"])
            st.session_state.corrections = []

        progress_bar = st.progress(0)
        status_text = st.empty()

        t0 = time.time()
        status_text.text("Running PPO update...")
        metrics = retrainer.retrain_round(timesteps=timesteps)
        elapsed = time.time() - t0
        progress_bar.progress(1.0)
        status_text.text(f"Complete in {elapsed:.1f}s")

        st.success("Retrain complete!")
        st.metric("Updated Overall Accuracy", f"{metrics['overall_accuracy']:.1%}")
        st.metric("Feedback Samples Used", metrics["feedback_samples"])

        if "retrain_history" not in st.session_state:
            st.session_state.retrain_history = []
        st.session_state.retrain_history.append({
            "round": len(st.session_state.retrain_history) + 1,
            "accuracy": metrics["overall_accuracy"],
            "samples": metrics["total_samples"],
        })


def _tab_accuracy_metrics():
    st.header("Accuracy Over Time")

    history = st.session_state.get("retrain_history", [])
    if not history:
        st.info("No retrain rounds completed yet. Accuracy chart will appear here after retraining.")
        return

    df = pd.DataFrame(history)
    fig = px.line(
        df, x="round", y="accuracy",
        title="Overall Accuracy After Each Retrain Round",
        labels={"round": "Retrain Round", "accuracy": "Accuracy"},
        markers=True,
    )
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(df.rename(columns={"round": "Round", "accuracy": "Accuracy", "samples": "Total Samples"}),
                 use_container_width=True)


# --- Diagnostic Table for Model vs Report Priority ---
def diagnostic_table():
    from pathlib import Path
    import streamlit as st
    from llm.pipeline import InferencePipeline

    labels_csv = Path('data/final/labels.csv')
    if not labels_csv.exists():
        st.warning("Labels CSV not found. Please check the path: data/final/labels.csv")
        return

    df = pd.read_csv(labels_csv)
    st.subheader('Diagnostic Table: Model vs Report Priority')
    st.markdown("Use this table to compare the report field against the actual current model prediction and the image encoder's damage guess.")

    max_rows = st.number_input('Number of rows to evaluate', min_value=1, max_value=50, value=10)
    if st.button('Run Diagnostic', type='primary'):
        pipeline = load_pipeline()
        results = []
        for row in df.head(int(max_rows)).itertuples(index=False):
            image_path = (labels_csv.parent / Path(row.image_file)).resolve()
            if not image_path.exists():
                results.append({
                    'image_file': row.image_file,
                    'report_priority': row.priority,
                    'damage_level': row.damage_level,
                    'model_priority': 'missing image',
                    'confidence': None,
                    'image_damage_guess': None,
                    'feature_norm': None,
                })
                continue

            image = Image.open(image_path).convert('RGB')
            try:
                prediction = pipeline.predict(image, row.text)
                img_feat = pipeline._encode_image(image)
                feature_norm = float(img_feat.norm().item())
                image_damage_guess = prediction.get('explanation', {}).get('damage_level')
                results.append({
                    'image_file': row.image_file,
                    'report_priority': row.priority,
                    'damage_level': row.damage_level,
                    'model_priority': prediction['priority'],
                    'confidence': f"{prediction['confidence']:.1%}",
                    'image_damage_guess': image_damage_guess or pipeline._image_damage_guess(img_feat),
                    'feature_norm': f"{feature_norm:.2f}",
                })
            except Exception as e:
                results.append({
                    'image_file': row.image_file,
                    'report_priority': row.priority,
                    'damage_level': row.damage_level,
                    'model_priority': 'error',
                    'confidence': None,
                    'image_damage_guess': None,
                    'feature_norm': None,
                })

        result_df = pd.DataFrame(results)
        result_df['mismatch'] = result_df['report_priority'] != result_df['model_priority']
        st.dataframe(result_df, use_container_width=True)
        mismatch_count = int(result_df['mismatch'].sum())
        st.write(f"**Mismatches found:** {mismatch_count} / {len(result_df)}")

if __name__ == "__main__":
    main()
