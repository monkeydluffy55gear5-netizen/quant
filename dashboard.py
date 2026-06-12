"""QUANTMIND operator dashboard — single file, read-only.

Run with:  streamlit run dashboard.py

This page READS the trade journal, state file and bar store. It can never
place orders. The single exception is the password-gated MANUAL FLATTEN
button at the bottom, which calls the existing kill-switch function — the
same one the Risk Fortress uses.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

st.set_page_config(page_title="QUANTMIND monitor", layout="wide")
st.title("QUANTMIND - read-only monitor")
st.caption("This page never places orders. Auto-refreshes every 60 seconds.")

# auto-refresh: st_autorefresh when available, plain meta tag otherwise
try:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=60_000, key="refresh")
except Exception:  # noqa: BLE001
    st.markdown('<meta http-equiv="refresh" content="60">',
                unsafe_allow_html=True)

RINGS = [  # (name, threshold as fraction, what it means)
    ("Per-trade risk", 0.005, "max 0.5% of equity risked per trade"),
    ("Strategy pause", 0.10, "strategy pauses at 10% drawdown"),
    ("Daily loss halt", 0.02, "no new entries past 2% daily loss"),
    ("Kill switch", 0.15, "everything flattens at 15% drawdown"),
    ("Capital floor", 0.50, "system dies below 50% of capital"),
]
CAPITAL = 2_500_000.0


def colour(consumed: float) -> str:
    return "🟢" if consumed < 0.5 else ("🟡" if consumed < 0.9 else "🔴")


# ---------------------------------------------------------------- journal
journal_df = pd.DataFrame()
try:
    from quantmind.monitoring.journal import TradeJournal
    journal_df = TradeJournal().load()
except Exception as e:  # noqa: BLE001
    st.warning(f"journal not readable: {e}")

# ------------------------------------------------------------------ state
state = None
flags = {}
state_positions: dict[str, dict] = {}
try:
    from quantmind.execution.state import StateStore
    state = StateStore()
    flags = {k: state.get_flag(k) for k in ("halted", "rearm_blocked")}
    snap = state.snapshot()
    for sym in snap["positions"]:
        state_positions[sym] = state.position(sym) or {}
except Exception as e:  # noqa: BLE001
    st.info(f"state file not found yet ({e}) - showing journal-only view")

# ------------------------------------------------------------ halt banner
if flags.get("halted") == "1":
    st.error("RECONCILE MISMATCH - TRADING IS HALTED ON PURPOSE. Check your "
             "positions in the Kite app, then clear manually (quantmind rearm).")
if flags.get("rearm_blocked") == "1":
    st.error("KILL SWITCH FIRED - re-arm is blocked until a human clears it "
             "after a written cause analysis.")

# -------------------------------------------------------------- positions
st.header("Open positions")
marks: dict[str, float] = {}
if state_positions:
    rows = []
    for sym, p in state_positions.items():
        mark = None
        try:
            from quantmind.data.store import BarStore
            mark = float(BarStore().load(sym, "1d")["close"].iloc[-1])
        except Exception:  # noqa: BLE001
            pass
        live = (mark - p["avg_price"]) * p["qty"] if mark else None
        rows.append(dict(symbol=sym, qty=p["qty"],
                         avg_price=round(p["avg_price"], 2),
                         stop_dist=round(p.get("stop_dist", 0), 1),
                         last_close=mark,
                         live_pnl=round(live) if live is not None else "n/a"))
        if mark:
            marks[sym] = mark
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
else:
    st.write("Flat - no open positions on record.")

# -------------------------------------------------------------- P&L curve
st.header("P&L")
if not journal_df.empty and "net_pnl" in journal_df.columns:
    pnl = journal_df["net_pnl"].astype(float)
    equity = CAPITAL + pnl.cumsum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Net P&L (realised)", f"Rs.{pnl.sum():,.0f}")
    c2.metric("Trades", len(pnl))
    dd = (equity.cummax().iloc[-1] - equity.iloc[-1]) / equity.cummax().iloc[-1]
    c3.metric("Current drawdown", f"{dd:.1%}")
    st.line_chart(equity.rename("equity (Rs.)"))
else:
    dd = 0.0
    st.write("No trades in the journal yet.")

# ------------------------------------------------------------------ rings
st.header("Risk rings")
daily_frac = 0.0
if not journal_df.empty and "ts" in journal_df.columns:
    j = journal_df.copy()
    j["ts"] = pd.to_datetime(j["ts"], errors="coerce", utc=True)
    today = j[j["ts"].dt.date == dt.date.today()]
    daily_frac = max(0.0, -today["net_pnl"].sum() / CAPITAL) if len(today) else 0.0
consumed_map = {
    "Per-trade risk": 0.0,
    "Strategy pause": dd / 0.10,
    "Daily loss halt": daily_frac / 0.02,
    "Kill switch": dd / 0.15,
    "Capital floor": dd / 0.50,
}
ring_rows = [dict(ring=name, meaning=meaning,
                  status=f"{colour(consumed_map[name])} "
                         f"{min(consumed_map[name], 1):.0%} consumed")
             for name, _f, meaning in RINGS]
st.dataframe(pd.DataFrame(ring_rows), use_container_width=True)

# ----------------------------------------------------------------- regime
st.header("Regime")
try:
    from quantmind.data.store import BarStore
    from quantmind.regime.classifier import classify
    bars = BarStore().load("NIFTY", "1d")
    st.write("Market regime (NIFTY daily):",
             classify(bars)["regime"].iloc[-1])
except Exception:  # noqa: BLE001
    st.write("Market regime: no data")
try:
    from quantmind.data.store import BarStore
    from quantmind.features.iv import iv_percentile, iv_rank
    vix = BarStore().load("INDIAVIX", "1d")["close"]
    st.write(f"IV regime (India VIX): rank {iv_rank(vix).iloc[-1]:.0f}, "
             f"percentile {iv_percentile(vix).iloc[-1]:.0f}")
except Exception:  # noqa: BLE001
    st.write("IV regime: no VIX data")

# ----------------------------------------------------------- today's fills
st.header("Today's orders / fills")
if not journal_df.empty and "ts" in journal_df.columns:
    j = journal_df.copy()
    j["ts"] = pd.to_datetime(j["ts"], errors="coerce", utc=True)
    today_rows = j[j["ts"].dt.date == dt.date.today()]
    st.dataframe(today_rows if len(today_rows) else
                 pd.DataFrame({"info": ["no fills today"]}),
                 use_container_width=True)
else:
    st.write("none")

# -------------------------------------------------------------- checklist
st.header("Operator daily checklist")
checks = {}
try:
    from quantmind.constants import is_expiry, is_trading_day
    checks["Market open today"] = is_trading_day(dt.date.today())
    checks["Expiry today (extra ELM margin!)"] = is_expiry(dt.date.today())
except Exception:  # noqa: BLE001
    pass
checks["Not halted"] = flags.get("halted") != "1"
checks["Kill switch not blocking"] = flags.get("rearm_blocked") != "1"
checks["Journal readable"] = not journal_df.empty
for label, ok in checks.items():
    st.write(("✅" if ok else "❌"), label)

# -------------------------------------------- EMERGENCY: manual flatten
st.divider()
st.subheader("EMERGENCY - MANUAL FLATTEN")
st.caption("Cancels every open order and exits every position at market "
           "protection. This is the ONLY button here that acts.")
pw = st.text_input("Operator password", type="password")
confirm = st.text_input('Type FLATTEN to confirm')
if st.button("FLATTEN EVERYTHING NOW", type="primary"):
    try:
        from quantmind.execution.secrets import load_secrets
        expected = load_secrets().get("dashboard_password")
        if not expected or pw != expected:
            st.error("Wrong or missing password.")
        elif confirm != "FLATTEN":
            st.error('Type FLATTEN (all caps) in the confirm box.')
        else:
            from quantmind.brain.recovery import kill_switch_flatten
            from quantmind.execution.broker import PaperBroker
            broker = PaperBroker()  # swap to ZerodhaKiteBroker in live deploys
            ok = kill_switch_flatten(broker, state or StateStore(),
                                     alert_fn=st.write, marks=marks)
            st.success("Flat confirmed." if ok else "CHECK BROKER - not flat!")
    except Exception as e:  # noqa: BLE001
        st.error(f"flatten failed: {e}")
