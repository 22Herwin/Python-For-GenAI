"""Module 20.6 - Streamlit metrics dashboard with deterministic demo data."""

import random
import pandas as pd
import streamlit as st

st.set_page_config(page_title="GenAI Metrics", layout="wide")
st.title("GenAI System Metrics")
rng = random.Random(42)
latencies = [max(1, rng.gauss(450, 80)) for _ in range(200)]
costs = [max(0, rng.gauss(.004, .001)) for _ in range(200)]
c1, c2, c3 = st.columns(3)
c1.metric("Requests", "1,420")
c2.metric("Average latency", f"{sum(latencies)/len(latencies):.0f} ms")
c3.metric("Average cost", f"${sum(costs)/len(costs):.5f}")
st.bar_chart(pd.DataFrame({"latency_ms": latencies}))
st.line_chart(pd.DataFrame({"rolling_cost": pd.Series(costs).rolling(20).mean()}))
