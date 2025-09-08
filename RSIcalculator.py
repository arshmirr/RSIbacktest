from __future__ import annotations
import io
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------
# Settings & horizons
# -----------------------
horizons: Dict[str, int] = {"1D": 1, "3D": 3, "7D": 7, "14D": 14, "1M": 21, "3M": 63}
st.set_page_config(page_title="RSI Buckets & Long/Short Backtester", layout="wide")

# -----------------------
# File upload
# -----------------------
st.sidebar.header("📊 Data Input")
file = st.sidebar.file_uploader("Upload Excel (Prices = sheet0, RSI = sheet1)", type=["xlsx"])

def normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a DateTimeIndex named 'Dates', ascending, no duplicates."""
    if not isinstance(df.index, pd.DatetimeIndex):
        for c in ["Dates", "Date", "date", "dates", "DATE", "DATES"]:
            if c in df.columns:
                df = df.copy()
                df[c] = pd.to_datetime(df[c])
                df = df.drop_duplicates(subset=c).set_index(c)
                break
        else:
            raise ValueError("No Date column found.")
    df.index = pd.to_datetime(df.index)
    df.index.name = "Dates"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df

def benchmark_index(cols: pd.Index) -> int:
    """Find the index of nifty200 benchmark column."""
    for i, c in enumerate(cols):
        if "nifty200" in str(c).lower() or "nse200" in str(c).lower():
            return i
    return 0

if file is None:
    st.info("📤 Please upload your Excel file to begin. Expected format: Prices on sheet 0, RSI on sheet 1.")
    st.stop()

# Load Excel file
try:
    xls = pd.ExcelFile(io.BytesIO(file.getvalue()))
except Exception:
    xls = pd.ExcelFile(file)

prices_raw = pd.read_excel(xls, sheet_name=0)
rsi_raw = pd.read_excel(xls, sheet_name=1)
prices = normalize_index(prices_raw).astype(float)
rsi = normalize_index(rsi_raw).astype(float)

# Align columns & dates
commoncols = prices.columns.intersection(rsi.columns)
if commoncols.empty:
    st.error("❌ No common tickers/columns between prices and RSI sheets.")
    st.stop()

prices = prices[commoncols]
rsi = rsi[commoncols]

commondates = prices.index.intersection(rsi.index)
prices = prices.loc[commondates]
rsi = rsi.loc[commondates]

# Display data info
st.sidebar.success(f"✅ Data loaded successfully!")
st.sidebar.info(f"📅 Date range: {prices.index[0].date()} to {prices.index[-1].date()}")
st.sidebar.info(f"🏢 Number of stocks: {len(prices.columns)}")
st.sidebar.info(f"📊 Number of days: {len(prices)}")

# -----------------------
# Bucket utilities
# -----------------------
def forward_returns(prices: pd.DataFrame, horizons_map: Dict[str, int]) -> Dict[int, pd.DataFrame]:
    """Calculate forward returns for different horizons."""
    out: Dict[int, pd.DataFrame] = {}
    for _name, h in horizons_map.items():
        out[h] = prices.shift(-h) / prices - 1.0
    return out

def rsi_buckets(rsi_row: pd.Series, q: int = 6) -> pd.Series:
    """Create RSI quantile buckets. Higher bucket number = higher RSI."""
    s = rsi_row.dropna().astype(float)
    ranks = s.rank(method="first", ascending=False)
    labels = list(range(q, 0, -1))  # [q, q-1, ..., 1]
    return pd.qcut(ranks, q=q, labels=labels)

def bucket_returns(prices: pd.DataFrame, rsi: pd.DataFrame, entrydate: pd.Timestamp, q: int = 6) -> pd.DataFrame:
    """Calculate single-day bucket returns (equal-weight within each bucket)."""
    entrydate = pd.to_datetime(entrydate)
    if entrydate not in rsi.index:
        raise KeyError(f"Selected Date {entrydate.date()} not in the RSI index")
   
    buckets = rsi_buckets(rsi.loc[entrydate], q=q)
    fwd = forward_returns(prices, horizons)
    bucket_index = sorted(buckets.unique(), reverse=True)

    result = pd.DataFrame(index=bucket_index)
    result["Count"] = buckets.value_counts().reindex(bucket_index).fillna(0).astype(int).values
   
    for name, h in horizons.items():
        if entrydate in fwd[h].index:
            row = fwd[h].loc[entrydate]
            vals = []
            for b in bucket_index:
                tickers = buckets[buckets == b].index
                vals.append(row.loc[tickers].mean(skipna=True))
            result[name] = vals
        else:
            result[name] = np.nan
   
    return result

def range_bucket_returns(prices: pd.DataFrame, rsi: pd.DataFrame,
                         start_date: pd.Timestamp, end_date: pd.Timestamp, q: int = 6) -> pd.DataFrame:
    """Average bucket returns across a date range."""
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    dates = rsi.index[(rsi.index >= start_date) & (rsi.index <= end_date)]
   
    if len(dates) == 0:
        raise ValueError("No dates in the selected range")

    fwd = forward_returns(prices, horizons)
    labels = list(range(q, 0, -1))
    agg: Dict[str, Dict[int, List[float]]] = {name: {b: [] for b in labels} for name in horizons.keys()}
    count_accum = pd.Series(0, index=labels, dtype=float)
    day_count = 0

    for t in dates:
        buckets = rsi_buckets(rsi.loc[t], q=q)
        counts_today = buckets.value_counts().reindex(labels).fillna(0)
        count_accum = count_accum.add(counts_today, fill_value=0)

        for name, h in horizons.items():
            if t in fwd[h].index:
                row = fwd[h].loc[t]
                for b in labels:
                    tickers = buckets[buckets == b].index
                    if len(tickers) > 0:
                        val = row.loc[tickers].mean(skipna=True)
                        if pd.notna(val):
                            agg[name][b].append(float(val))
        day_count += 1

    result = pd.DataFrame(index=sorted(labels, reverse=True))
    result["AvgCount"] = (count_accum / max(day_count, 1)).reindex(result.index).round(1)
   
    for name in horizons.keys():
        vals = []
        by_bucket = agg[name]
        for b in result.index:
            series = by_bucket[b]
            vals.append(np.mean(series) if len(series) else np.nan)
        result[name] = vals
   
    return result

# -----------------------
# Long/Short engine
# -----------------------
def longshort(
    t: pd.Timestamp,
    rsi_row: pd.Series,
    rets_next: pd.Series,
    benchmark_col: str,
    n: int,
    method: str,
    seed: int,
    q: int,
    long_bucket: Optional[int] = None,
    short_bucket: Optional[int] = None,
    exposure: str = "longshort"
) -> Tuple:
    """Execute long/short strategy for a single day."""
   
    bench_val = rsi_row.get(benchmark_col, np.nan)
    if np.isnan(bench_val):
        return np.nan, np.nan, 0, 0, [], [], np.nan, np.nan

    # Get universe excluding benchmark
    uni = rsi_row.dropna()
    if benchmark_col in uni.index:
        uni = uni.drop(index=benchmark_col)

    if method == "top_bottom":
        # Divide into above/below benchmark RSI
        above = uni[uni > bench_val]
        below = uni[uni < bench_val]
       
        # Select top N from above and bottom N from below
        longs = above.sort_values(ascending=False).head(n).index.tolist()
        shorts = below.sort_values(ascending=True).head(n).index.tolist()
       
    elif method == "bucket_select":
        # Use bucket selection
        buckets = rsi_buckets(rsi_row, q=q)
        longs = buckets[buckets == long_bucket].index.tolist() if long_bucket is not None else []
        shorts = buckets[buckets == short_bucket].index.tolist() if short_bucket is not None else []
       
    else:  # random_qualifiers
        # Divide into above/below benchmark RSI
        above = uni[uni > bench_val]
        below = uni[uni < bench_val]
       
        # Random selection
        rng = np.random.default_rng(seed + int(t.toordinal()))
        longs = rng.choice(above.index, size=min(n, len(above)), replace=False).tolist() if len(above) else []
        shorts = rng.choice(below.index, size=min(n, len(below)), replace=False).tolist() if len(below) else []

    # Calculate returns for each leg
    long_vec = rets_next.reindex(longs).astype(float).dropna()
    short_vec = rets_next.reindex(shorts).astype(float).dropna()

    long_count = len(long_vec)
    short_count = len(short_vec)

    # Equal-weight within each leg
    long_leg_ret = float(long_vec.mean()) if long_count > 0 else 0.0
    short_leg_ret = float(short_vec.mean()) if short_count > 0 else 0.0

    # Calculate portfolio return based on exposure
    if exposure == "long_only":
        port_ret = long_leg_ret
    elif exposure == "short_only":
        port_ret = -short_leg_ret
    else:  # longshort
        port_ret = 0.5 * long_leg_ret - 0.5 * short_leg_ret

    bench_ret = float(rets_next.get(benchmark_col, np.nan))
   
    return port_ret, bench_ret, long_count, short_count, longs, shorts, long_leg_ret, short_leg_ret

def backtest(
    prices: pd.DataFrame,
    rsi: pd.DataFrame,
    benchmark_col: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    n: int,
    method: str,
    seed: int,
    long_bucket: Optional[int] = None,
    short_bucket: Optional[int] = None,
    q: int = 6,
    exposure: str = "longshort",
    initial_capital: float = 100
) -> pd.DataFrame:
    """Run complete backtest over date range."""
   
    rets_daily = prices.pct_change()
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
   
    # Get dates in range (excluding last date as we need next day returns)
    dates = rsi.index[(rsi.index >= start_date) & (rsi.index < end_date)]
   
    if len(dates) == 0:
        st.warning("No valid dates in the selected range")
        return pd.DataFrame()
   
    records: List[Dict] = []
   
    # Initialize capital
    port_cap = float(initial_capital)
    bench_cap = float(initial_capital)
   
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
   
    for i, t in enumerate(dates):
        # Update progress
        progress_bar.progress((i + 1) / len(dates))
        status_text.text(f"Processing date {i+1}/{len(dates)}: {t.date()}")
       
        # Get next trading day
        idx = prices.index.get_loc(t)
        if idx >= len(prices) - 1:
            continue  # Skip if no next day
           
        t1 = prices.index[idx + 1]
        rets_next = rets_daily.loc[t1]
       
        # Execute strategy
        port_ret, bench_ret, lc, sc, longs, shorts, long_leg_ret, short_leg_ret = longshort(
            t, rsi.loc[t], rets_next, benchmark_col, n, method, seed,
            q=q, long_bucket=long_bucket, short_bucket=short_bucket, exposure=exposure
        )
       
        if np.isnan(port_ret) or np.isnan(bench_ret):
            continue
       
        # Calculate capital allocations
        if exposure == "longshort":
            long_alloc = 0.5 * port_cap
            short_alloc = 0.5 * port_cap
        elif exposure == "long_only":
            long_alloc = 1.0 * port_cap
            short_alloc = 0.0
        else:  # short_only
            long_alloc = 0.0
            short_alloc = 1.0 * port_cap
       
        # Calculate P&L
        port_pnl = port_cap * port_ret
        bench_pnl = bench_cap * bench_ret
       
        # Update capital
        port_cap_next = port_cap + port_pnl
        bench_cap_next = bench_cap + bench_pnl
       
        # Calculate excess return
        excess_ret = port_ret - bench_ret
       
        # Store results
        records.append({
            "Date": t1,
            "PortfolioRet": port_ret,
            "BenchmarkRet": bench_ret,
            "ExcessRet": excess_ret,
            "LongCount": lc,
            "ShortCount": sc,
            "LongLegRet": long_leg_ret,
            "ShortLegRet": short_leg_ret,
            "PortfolioPnL": port_pnl,
            "BenchmarkPnL": bench_pnl,
            "PortfolioCapital": port_cap_next,
            "BenchmarkCapital": bench_cap_next,
            "LongTickers": ", ".join(longs[:5]) + ("..." if len(longs) > 5 else ""),
            "ShortTickers": ", ".join(shorts[:5]) + ("..." if len(shorts) > 5 else "")
        })
       
        # Update capital for next iteration
        port_cap = port_cap_next
        bench_cap = bench_cap_next
   
    # Clear progress indicators
    progress_bar.empty()
    status_text.empty()
   
    if not records:
        return pd.DataFrame()
   
    return pd.DataFrame.from_records(records).set_index("Date")

# -----------------------
# UI
# -----------------------
st.title("📈 RSI Strategy Backtester")
st.markdown("---")

bench_index_default = benchmark_index(prices.columns)
bucket_tab, longshort_tab = st.tabs(["📊 RSI Buckets", "💹 Long/Short Backtest"])

# --- Buckets tab ---
with bucket_tab:
    st.subheader("RSI Bucket Returns Analysis")
    st.caption("Buckets are numbered by RSI ranking: Higher bucket number = Higher RSI")
   
    col1, col2, col3 = st.columns(3)
    with col1:
        start_date_b = st.selectbox(
            "Start Date",
            options=prices.index,
            index=max(0, len(prices.index) - 60) if len(prices.index) > 60 else 0,
            format_func=lambda d: d.date().isoformat(),
            key="bucket_start"
        )
    with col2:
        end_date_b = st.selectbox(
            "End Date (inclusive)",
            options=prices.index,
            index=len(prices.index) - 1,
            format_func=lambda d: d.date().isoformat(),
            key="bucket_end"
        )
    with col3:
        q_buckets = st.slider("Number of Buckets", 3, 10, 6, 1, key="bucket_q")
   
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📅 Calculate Single Day Buckets"):
            try:
                with st.spinner("Calculating..."):
                    table = bucket_returns(prices, rsi, pd.to_datetime(end_date_b), q=q_buckets)
                   
                st.success("Single day bucket analysis complete!")
                fmt = {c: "{:.2%}" for c in table.columns if c != "Count"}
                st.dataframe(table.style.format(fmt).background_gradient(cmap='RdYlGn', axis=0))
               
                csv = table.to_csv(index=True).encode("utf-8")
                st.download_button(
                    "📥 Download Single Day Results (CSV)",
                    csv,
                    file_name=f"buckets_single_{end_date_b.date()}.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"Error: {e}")
   
    with col2:
        if st.button("📆 Calculate Range Average Buckets", type="primary"):
            try:
                with st.spinner("Calculating range averages..."):
                    table_avg = range_bucket_returns(
                        prices, rsi,
                        pd.to_datetime(start_date_b),
                        pd.to_datetime(end_date_b),
                        q=q_buckets
                    )
               
                st.success("Range average analysis complete!")
                fmt = {c: "{:.2%}" for c in table_avg.columns if c != "AvgCount"}
                st.dataframe(table_avg.style.format(fmt).background_gradient(cmap='RdYlGn', axis=0))
               
                csv = table_avg.to_csv(index=True).encode("utf-8")
                st.download_button(
                    "📥 Download Range Average Results (CSV)",
                    csv,
                    file_name=f"buckets_range_{start_date_b.date()}_to_{end_date_b.date()}.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"Error: {e}")

# --- Long/Short tab ---
with longshort_tab:
    st.subheader("Long/Short Strategy Backtester")
   
    # Date and benchmark selection
    col1, col2, col3 = st.columns(3)
    with col1:
        start_date = st.selectbox(
            "Start Date",
            options=prices.index[:-1],  # Exclude last date
            index=max(0, len(prices.index) - 101) if len(prices.index) > 101 else 0,
            format_func=lambda d: d.date().isoformat(),
            key="ls_start"
        )
    with col2:
        end_date = st.selectbox(
            "End Date",
            options=prices.index[1:],  # Exclude first date
            index=len(prices.index) - 2,
            format_func=lambda d: d.date().isoformat(),
            key="ls_end"
        )
    with col3:
        benchmark_col = st.selectbox(
            "Benchmark Column",
            options=list(prices.columns),
            index=bench_index_default,
            key="benchmark"
        )
   
    # Strategy selection
    st.markdown("#### Strategy Configuration")
    col1, col2 = st.columns(2)
   
    with col1:
        method = st.radio(
            "Selection Method",
            options=["top_bottom", "random_qualifiers", "bucket_select"],
            format_func=lambda x: {
                "top_bottom": "Top/Bottom (Highest/Lowest RSI)",
                "random_qualifiers": "Random Selection",
                "bucket_select": "Bucket Selection"
            }[x],
            index=0
        )
       
        if method != "bucket_select":
            n = st.slider("Stocks per Side", 5, 50, 20, 1)
        else:
            n = 0  # Not used in bucket method
   
    with col2:
        exposure = st.radio(
            "Exposure Type",
            options=["longshort", "long_only", "short_only"],
            format_func=lambda x: {
                "longshort": "Long+Short (50/50)",
                "long_only": "Long Only",
                "short_only": "Short Only"
            }[x],
            index=0
        )
       
        if method == "random_qualifiers":
            seed = st.number_input("Random Seed", min_value=0, value=42, step=1)
        else:
            seed = 42  # Default seed
   
    # Bucket selection (if method is bucket_select)
    q_ls = 6
    long_bucket = short_bucket = None
    if method == "bucket_select":
        st.markdown("#### Bucket Selection")
        q_ls = st.slider("Number of Buckets", 3, 10, 6, 1, key="ls_q")
       
        col1, col2 = st.columns(2)
        with col1:
            long_bucket = st.selectbox(
                "Long Bucket (Higher = Higher RSI)",
                options=list(range(q_ls, 0, -1)),
                index=0
            )
        with col2:
            short_bucket = st.selectbox(
                "Short Bucket (Lower = Lower RSI)",
                options=list(range(q_ls, 0, -1)),
                index=q_ls - 1
            )
   
    # Initial capital
    initial_capital = st.number_input(
        "Initial Capital (units)",
        min_value=1.0,
        value=100.0,
        step=1.0
    )
   
    # Run backtest button
    if st.button("🚀 Run Backtest", type="primary"):
        try:
            # Validate dates
            if pd.to_datetime(start_date) >= pd.to_datetime(end_date):
                st.error("End date must be after start date")
            else:
                with st.spinner("Running backtest..."):
                    bt = backtest(
                        prices, rsi, benchmark_col,
                        pd.to_datetime(start_date),
                        pd.to_datetime(end_date),
                        n, method, seed,
                        q=q_ls,
                        long_bucket=long_bucket,
                        short_bucket=short_bucket,
                        exposure=exposure,
                        initial_capital=initial_capital
                    )
               
                if bt.empty:
                    st.warning("No results generated. Please check your date range.")
                else:
                    st.success(f"Backtest complete! Processed {len(bt)} trading days")
                   
                    # Display capital paths chart
                    st.markdown("### 📊 Capital Paths")
                    st.caption(f"Starting capital: {initial_capital:.0f} units")
                   
                    chart_data = bt[["PortfolioCapital", "BenchmarkCapital"]].copy()
                    chart_data.columns = ["Portfolio", "Benchmark"]
                    st.line_chart(chart_data, height=400)
                   
                    # Calculate summary statistics
                    st.markdown("### 📈 Performance Summary")
                    col1, col2, col3, col4 = st.columns(4)
                   
                    final_port = bt["PortfolioCapital"].iloc[-1]
                    final_bench = bt["BenchmarkCapital"].iloc[-1]
                    total_ret_port = (final_port / initial_capital - 1) * 100
                    total_ret_bench = (final_bench / initial_capital - 1) * 100
                   
                    with col1:
                        st.metric(
                            "Portfolio Final Value",
                            f"{final_port:.2f}",
                            f"{total_ret_port:+.2f}%"
                        )
                    with col2:
                        st.metric(
                            "Benchmark Final Value",
                            f"{final_bench:.2f}",
                            f"{total_ret_bench:+.2f}%"
                        )
                    with col3:
                        st.metric(
                            "Excess Return",
                            f"{total_ret_port - total_ret_bench:+.2f}%"
                        )
                    with col4:
                        avg_stocks = (bt["LongCount"].mean() + bt["ShortCount"].mean())
                        st.metric(
                            "Avg Total Positions",
                            f"{avg_stocks:.0f}"
                        )
                   
                    # Display detailed table
                    st.markdown("### 📋 Daily Trading Ledger")
                   
                    # Format the dataframe for display
                    display_df = bt.copy()
                   
                    # Define formatting
                    fmt_pct = ["PortfolioRet", "BenchmarkRet", "ExcessRet", "LongLegRet", "ShortLegRet"]
                    fmt_money = ["PortfolioPnL", "BenchmarkPnL", "PortfolioCapital", "BenchmarkCapital"]
                   
                    fmt_map = {}
                    for col in fmt_pct:
                        if col in display_df.columns:
                            fmt_map[col] = "{:.3%}"
                    for col in fmt_money:
                        if col in display_df.columns:
                            fmt_map[col] = "{:,.2f}"
                   
                    # Apply formatting and display
                    st.dataframe(
                        display_df.style.format(fmt_map).background_gradient(
                            subset=["ExcessRet"],
                            cmap='RdYlGn',
                            vmin=-0.05,
                            vmax=0.05
                        ),
                        height=400
                    )
                   
                    # Download button
                    csv = bt.to_csv(index=True).encode("utf-8")
                    st.download_button(
                        " Download Complete Backtest Results (CSV)",
                        csv,
                        file_name=f"backtest_{method}_{exposure}_{start_date.date()}_to_{end_date.date()}.csv",
                        mime="text/csv"
                    )
                   
        except Exception as e:
            st.error(f"Backtest failed: {str(e)}")
            st.exception(e)
