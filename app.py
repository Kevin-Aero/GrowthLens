import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px

from engine import generate, funnel, retention, experiment, insights
from storage import load, save
from advanced import campaigns, recommendations, sample_size, weekly_anomalies, churn_model, segment_summary
from ai import interpret

st.set_page_config(page_title="GrowthLens", layout="wide")
st.title("GrowthLens | Growth intelligence")
st.caption("Synthetic wealth-tech data • not real customer outcomes")

database_path = os.getenv("GROWTHLENS_DB", "data/growthlens.db")
with st.sidebar.expander("Data source"):
    users_file = st.file_uploader("Users CSV", type="csv")
    events_file = st.file_uploader("Events CSV", type="csv")
    if st.button("Import dataset") and users_file and events_file:
        try:
            save(database_path, pd.read_csv(users_file), pd.read_csv(events_file))
            st.success("Dataset saved.")
            st.rerun()
        except (ValueError, KeyError) as error:
            st.error(str(error))
    if st.button("Reset synthetic dataset"):
        save(database_path, *generate())
        st.rerun()

users, events = load(database_path)
channels = ["All"] + sorted(users.channel.unique())
selected_channel = st.sidebar.selectbox("Acquisition channel", channels)
if selected_channel != "All":
    users = users[users.channel == selected_channel]
    events = events[events.user_id.isin(users.user_id)]

funnel_data = funnel(users)
retention_data = retention(users, events)
try:
    experiment_data = experiment(users)
except ValueError:
    st.warning("Both experiment groups are required for this filter.")
    st.stop()

summary = insights(funnel_data, retention_data, experiment_data)
metrics = st.columns(3)
metrics[0].metric("Users", f"{len(users):,}")
metrics[1].metric("Investment conversion", f"{users.converted.mean():.1%}")
metrics[2].metric("Mean cohort D30", f"{retention_data[30].mean():.1%}")

tabs = st.tabs(["Funnel", "Retention", "Experiment lab", "Segments", "Insights & reports", "Diagnostics"])
with tabs[0]:
    st.plotly_chart(px.funnel(funnel_data.reset_index(), x="users", y="index"), use_container_width=True)
    st.dataframe(funnel_data, use_container_width=True)
with tabs[1]:
    st.plotly_chart(px.imshow(retention_data, text_auto=".0%", aspect="auto", zmin=0, zmax=1), use_container_width=True)
    st.dataframe(retention_data, use_container_width=True)
with tabs[2]:
    st.subheader("Outcome comparisons within the simulated experiment")
    st.dataframe(campaigns(users), use_container_width=True)
    st.write("Estimated sample per arm for +2 percentage points:", sample_size(.14, .02))
    st.json(experiment_data)
    st.caption("Three funnel milestones from one randomized assignment, not three independent campaigns. Check sample ratio mismatch and adequate counts.")
with tabs[3]:
    st.write(summary)
    st.subheader("Experiment hypotheses")
    st.dataframe(recommendations(funnel_data), use_container_width=True)
    question = st.text_input("Ask the growth analyst", value="What should we test next?")
    if st.button("Generate LLM interpretation"):
        try:
            st.write(interpret({
                "summary": summary, "funnel": funnel_data.to_dict(),
                "retention": retention_data.to_dict(), "experiment": experiment_data,
            }, question))
        except Exception as error:
            st.error(f"LLM unavailable. Check API key, model and billing. Details: {error}")
    report = summary + "\n\n" + funnel_data.to_csv() + "\n" + retention_data.to_csv() + "\n" + json.dumps(experiment_data, indent=2)
    st.download_button("Download business report", report, "growth_report.txt")
with tabs[4]:
    st.subheader("Weekly conversion diagnostics")
    st.dataframe(weekly_anomalies(users), use_container_width=True)
    st.caption("Exploratory flags only; establish alert precision and minimum volume before operational use.")
    if st.button("Evaluate exploratory churn model"):
        try:
            st.json(churn_model(users, events))
            st.info("The model uses signup-time channel and D1/D7 activity to predict D30 inactivity. Compare its Brier score with the constant baseline; all outcomes are synthetic.")
        except ValueError as error:
            st.warning(str(error))
