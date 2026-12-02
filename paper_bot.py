#!/usr/bin/env python3
"""Profit Desk paper bot.  MODE: PAPER.  No keys, no wallets, no real orders.

Run it ONCE PER HOUR (e.g. at minute 5) from a scheduler:
    python bot/paper_bot.py            # one live run (OKX public data)
    python bot/paper_bot.py --health   # hourly health check (section 11)
    python bot/paper_bot.py --resume   # after you reviewed a kill switch

Each run is stateless apart from bot/state.json (atomic writes) and trades.csv
(deduplicated by trade_id), so a crash and restart never duplicates a trade.

What it does every run
  1. checks open paper positions against the new 1h bars (stops fill at the stop,
     or at the open if the bar gaps through it)
  2. once per UTC day (first run after 01:00): uses CLOSED daily bars only, updates
     trailing stops, applies exit rules, then looks for new entries. Fills use the
     00:00 open of the new day (the bar after the signal bar = 1-bar delay).
  3. enforces the limits in config.json: 1% risk/trade, 3 open max, 2x leverage,
     -3% daily loss, -15% kill switch, event blackout from calendar.md
Only strategies listed in config "approved" trade. "shadow" strategies (not yet
approved) trade ONLY if "shadow_enabled" is true, and every row is labelled.
"""
import argparse, csv, json, math, os, re, sys
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd

HEAD = ("trade_id,strategy,mode,market,side,entry_time,entry_price,size,stop,target,exit_time,exit_price,"
        "fees,funding,slippage,pnl,r_multiple,setup_score,regime,backtest_id,backtest_expected_r,notes").split(",")
UTC = dt.timezone.utc


class Ctx:
    def __init__(self, root, quiet=False):
        self.root = Path(root)
        # normal layout: ProfitDesk/bot/config.json. Flat layout (GitHub): config.json next to this file.
        self.bot = self.root / "bot" if (self.root / "bot" / "config.json").exists() else self.root
        self.logs = self.bot / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.cfg = json.load(open(self.bot / "config.json"))
        self.state_path = self.bot / "state.json"
        self.trades = self.root / "trades.csv"
        self.alerts = self.bot / "alerts.md"
        self.quiet = quiet

    def log(self, now, msg):
        line = f"{now:%Y-%m-%d %H:%M:%S} UTC | {msg}"
        with open(self.logs / f"{now:%Y-%m-%d}.log", "a") as f:
            f.write(line + "\n")
        if not self.quiet:
            print(line)

    def alert(self, now, msg):
        with open(self.alerts, "a") as f:
            f.write(f"- {now:%Y-%m-%d %H:%M} UTC  {msg}\n")
        self.log(now, "ALERT: " + msg)


# ------------------------------------------------------------------ state
def load_state(ctx):
    if ctx.state_path.exists():
        return json.load(open(ctx.state_path))
    cap = ctx.cfg["capital"]
    return dict(cash=cap, high=cap, day=None, day_start_equity=cap, positions=[], last_run=None,
                last_daily=None, killed=False, entries_blocked_day=None)


def save_state(ctx, st):
    tmp = ctx.state_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ctx.state_path)  # atomic


def append_trade(ctx, row):
    """Dedupe by trade_id so a restart after a crash cannot double-log."""
    exists = ctx.trades.exists() and ctx.trades.stat().st_size > 0
    if exists:
        with open(ctx.trades) as f:
            if any(r.split(",", 1)[0] == row["trade_id"] for r in f.read().splitlines()[1:]):
                return False
    with open(ctx.trades, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEAD)
        if not exists:
            w.writeheader()
        w.writerow(row)
    return True


# ------------------------------------------------------------------ data sources
class OKXSource:
    """Live public data. Reads only. Retries once, then raises (caller never loops)."""
    def __init__(self, coins):
        import ccxt
        self.ex = ccxt.okx({"enableRateLimit": True, "options": {"defaultType": "swap"}})
        self.ex.load_markets()
        self.sym = {c: f"{c}/USDT:USDT" for c in coins}

    def _try(self, fn):
        try:
            return fn()
        except Exception:
            return fn()

    def _frame(self, rows):
        d = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        d["t"] = pd.to_datetime(d.ts, unit="ms", utc=True)
        return d.set_index("t")[["open", "high", "low", "close", "volume"]]

    def hourly(self, coin, start, now):
        cur = int(pd.Timestamp(start).timestamp() * 1000)
        now_ms = int(pd.Timestamp(now).timestamp() * 1000)
        rows = []
        for _ in range(60):  # 100 bars per call; pages if the bot was down for a while
            batch = self._try(lambda: self.ex.fetch_ohlcv(self.sym[coin], "1h", since=cur, limit=100))
            if not batch:
                break
            rows += batch
            nxt = batch[-1][0] + 3_600_000
            if nxt <= cur or nxt >= now_ms:
                break
            cur = nxt
        if not rows:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        d = self._frame(rows)
        d = d[~d.index.duplicated()]
        return d[d.index <= pd.Timestamp(now) - pd.Timedelta(hours=1)]

    def daily(self, coin, now):
        rows = self._try(lambda: self.ex.fetch_ohlcv(self.sym[coin], "1d", limit=300))
        d = self._frame(rows)
        return d[d.index <= pd.Timestamp(now) - pd.Timedelta(days=1)]

    def round_amount(self, coin, size):
        try:
            return float(self.ex.amount_to_precision(self.sym[coin], size))
        except Exception:
            return math.floor(size * 1e6) / 1e6


class CsvSource:
    """Replay of saved candles, for tests. Same interface as OKXSource."""
    def __init__(self, csv_dir, coins):
        self.H, self.D = {}, {}
        for c in coins:
            d = pd.read_csv(Path(csv_dir) / f"{c}_1h.csv")
            d["t"] = pd.to_datetime(d.ts, unit="ms", utc=True)
            d = d.set_index("t").sort_index()[["open", "high", "low", "close", "volume"]]
            self.H[c] = d
            g = d.resample("1D")
            b = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
                              "close": g.close.last(), "volume": g.volume.sum(), "n": g.close.count()})
            self.D[c] = b[b.n == 24].drop(columns="n")
        self.override = {}  # coin -> DataFrame replacing hourly bars (used by tests)

    def hourly(self, coin, start, now):
        d = self.override.get(coin, self.H[coin])
        i0 = d.index.searchsorted(pd.Timestamp(start), side="left")
        i1 = d.index.searchsorted(pd.Timestamp(now) - pd.Timedelta(hours=1), side="right")
        return d.iloc[i0:i1]

    def daily(self, coin, now):
        d = self.D[coin]
        i1 = d.index.searchsorted(pd.Timestamp(now) - pd.Timedelta(days=1), side="right")
        return d.iloc[max(0, i1 - 300):i1]

    def round_amount(self, coin, size):
        return math.floor(size * 1e6) / 1e6


# ------------------------------------------------------------------ strategies (same rules as the backtests)
def _atr14(d):
    pc = d.close.shift(1)
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return float(tr.rolling(14).mean().iloc[-1])


def sig_T13(d, p):  # squeeze breakout (idea 13)
    rg = ((d.high - d.low) / d.close).rolling(10).mean()
    sq = (rg <= rg.rolling(90).quantile(p["q"])).shift(1, fill_value=False)
    if not bool(sq.iloc[-1]):
        return 0
    if d.close.iloc[-1] > d.high.rolling(10).max().shift(1).iloc[-1]:
        return 1
    if d.close.iloc[-1] < d.low.rolling(10).min().shift(1).iloc[-1]:
        return -1
    return 0


def sig_T15(d, p):  # post-spike drift (idea 15)
    rg = (d.high - d.low) / d.close
    if not rg.iloc[-1] > p["mult"] * rg.rolling(30).mean().shift(1).iloc[-1]:
        return 0
    return int(np.sign(d.close.iloc[-1] - d.open.iloc[-1]))


def sig_T1(d, p):  # long daily breakout (idea 1)
    return 1 if d.close.iloc[-1] > d.high.rolling(p["N"]).max().shift(1).iloc[-1] else 0


def exit_T1(d, pos):
    return d.close.iloc[-1] < d.low.rolling(20).min().shift(1).iloc[-1]


SIGNALS = {"T13": sig_T13, "T15": sig_T15, "T1": sig_T1}
EXITS = {"T1": exit_T1}


# ------------------------------------------------------------------ helpers
def enabled_strategies(cfg):
    names = list(cfg.get("approved", []))
    if cfg.get("shadow_enabled"):
        names += [s for s in cfg.get("shadow", []) if s not in names]
    return names


def parse_blackouts(ctx):
    p = ctx.root / "calendar.md"
    out = []
    if p.exists():
        for m in re.finditer(r"\|\s*(?:CPI|FOMC)[^|]*\|\s*(\d{4}-\d{2}-\d{2})\s+\w+\s+(\d{2}:\d{2})", p.read_text()):
            out.append(pd.Timestamp(f"{m.group(1)} {m.group(2)}", tz="UTC"))
    return out


def regime_at(src, now):
    try:
        d = src.daily("BTC", now)
        c, s = d.close, d.close.rolling(50).mean()
        if c.iloc[-1] > s.iloc[-1] and s.iloc[-1] > s.iloc[-11]:
            return "bull"
        if c.iloc[-1] < s.iloc[-1] and s.iloc[-1] < s.iloc[-11]:
            return "bear"
        return "chop"
    except Exception:
        return ""


def mark_equity(ctx, st, src, now):
    eq = st["cash"]
    for p in st["positions"]:
        try:
            h = src.hourly(p["coin"], pd.Timestamp(now) - pd.Timedelta(hours=3), now)
            px = float(h.close.iloc[-1]) if len(h) else p["entry_px"]
        except Exception:
            px = p["entry_px"]
        eq += p["side"] * (px - p["entry_px"]) * p["size"]
    return eq


def close_pos(ctx, st, p, exit_px, exit_t, reason, now):
    cfg = ctx.cfg
    exit_t = pd.Timestamp(exit_t)
    ent_t = pd.Timestamp(p["entry_t"])
    hours = max((exit_t - ent_t).total_seconds() / 3600, 1.0)
    notional_in, notional_out = p["entry_px"] * p["size"], exit_px * p["size"]
    fees = (notional_in + notional_out) * cfg["fee"]
    slip = (notional_in + notional_out) * cfg["slippage"]
    funding = notional_in * hours / 8 * cfg["funding_8h_long"] if p["side"] == 1 else 0.0
    gross = p["side"] * (exit_px - p["entry_px"]) * p["size"]
    pnl = gross - fees - slip - funding
    risk_amt = p["size"] * p["dist"]
    meta = cfg["strategies"].get(p["strat"], {})
    shadow = p["strat"] not in cfg.get("approved", [])
    row = dict(trade_id=p["id"], strategy=p["strat"], mode="PAPER", market=f"{p['coin']}-USDT-PERP",
               side="LONG" if p["side"] == 1 else "SHORT", entry_time=ent_t.isoformat(),
               entry_price=round(p["entry_px"], 8), size=p["size"], stop=round(p["stop0"], 8), target="",
               exit_time=exit_t.isoformat(), exit_price=round(exit_px, 8), fees=round(fees, 4),
               funding=round(funding, 4), slippage=round(slip, 4), pnl=round(pnl, 4),
               r_multiple=round(pnl / risk_amt, 4) if risk_amt else "", setup_score="",
               regime=p.get("regime", ""), backtest_id=meta.get("backtest_id", ""),
               backtest_expected_r=meta.get("expected_r", ""),
               notes=("SHADOW (not approved, 5/7 gates) " if shadow else "") + reason)
    append_trade(ctx, row)
    st["cash"] += pnl
    st["positions"] = [x for x in st["positions"] if x["id"] != p["id"]]
    ctx.log(now, f"EXIT {p['strat']} {p['coin']} {row['side']} @ {exit_px:.6g} ({reason}) pnl {pnl:+.2f} R {row['r_multiple']}")


def open_pos(ctx, st, src, now, strat, coin, side, px, atr, entry_t, regime):
    cfg = ctx.cfg
    meta = cfg["strategies"][strat]
    dist = meta["stop_mult"] * atr
    if not (np.isfinite(dist) and dist > 0):
        raise ValueError("refusing to open a position without a valid stop")
    eq = mark_equity(ctx, st, src, now)
    notional = eq * cfg["risk_per_trade"] / (dist / px)
    used = sum(p["entry_px"] * p["size"] for p in st["positions"])
    notional = min(notional, cfg["max_leverage"] * eq - used)
    if notional < cfg.get("min_notional", 5.0):
        ctx.log(now, f"SKIP {strat} {coin}: leverage cap leaves no room")
        return False
    size = src.round_amount(coin, notional / px)
    if size <= 0:
        return False
    stop = px - side * dist
    pos = dict(id=f"{strat}-{coin}-{pd.Timestamp(entry_t):%Y%m%d%H}", strat=strat, coin=coin, side=side,
               entry_t=pd.Timestamp(entry_t).isoformat(), entry_px=float(px), size=float(size), dist=float(dist),
               stop=float(stop), stop0=float(stop), trailing=bool(meta["trailing"]), max_hold=meta.get("max_hold"),
               bars_held=0, next_check=pd.Timestamp(entry_t).isoformat(), regime=regime)
    assert np.isfinite(pos["stop"]), "every position needs a stop"
    st["positions"].append(pos)
    ctx.log(now, f"ENTRY {strat} {coin} {'LONG' if side == 1 else 'SHORT'} @ {px:.6g} size {size:.6g} "
                 f"stop {stop:.6g} risk {size * dist:.2f} ({size * dist / eq * 100:.2f}% of equity)")
    return True


# ------------------------------------------------------------------ one run
def run_once(ctx, src, now):
    cfg = ctx.cfg
    now = pd.Timestamp(now)
    ctx.log(now, "MODE: PAPER")
    st = load_state(ctx)
    if st["killed"]:
        ctx.log(now, "KILL SWITCH is on. Nothing runs until you review and run --resume.")
        return st
    today = f"{now:%Y-%m-%d}"
    today0 = pd.Timestamp(today, tz="UTC")

    # 1. stops against the new hourly bars
    for p in list(st["positions"]):
        try:
            bars = src.hourly(p["coin"], p["next_check"], now)
        except Exception as e:
            ctx.log(now, f"ERROR data {p['coin']}: {type(e).__name__}: {e}")
            try:
                bars = src.hourly(p["coin"], p["next_check"], now)  # one retry only
            except Exception as e2:
                ctx.alert(now, f"Data failed twice for {p['coin']} ({type(e2).__name__}). Closing paper position {p['id']} at entry price estimate.")
                close_pos(ctx, st, p, p["entry_px"], now, "forced close: data failure twice", now)
                continue
        for t, b in bars.iterrows():
            hit = (p["side"] == 1 and b.low <= p["stop"]) or (p["side"] == -1 and b.high >= p["stop"])
            if hit:
                fill = min(b.open, p["stop"]) if p["side"] == 1 else max(b.open, p["stop"])
                close_pos(ctx, st, p, float(fill), t, "stop", now)
                break
            p["next_check"] = (t + pd.Timedelta(hours=1)).isoformat()

    eq = mark_equity(ctx, st, src, now)
    if st["day"] != today:
        st["day"], st["day_start_equity"] = today, eq
    st["high"] = max(st["high"], eq)

    # 2. kill switch
    if eq <= st["high"] * (1 - cfg["kill_switch_dd"]):
        for p in list(st["positions"]):
            h = src.hourly(p["coin"], now - pd.Timedelta(hours=2), now)
            px = float(h.close.iloc[-1]) if len(h) else p["entry_px"]
            close_pos(ctx, st, p, px, now, "kill switch", now)
        st["killed"] = True
        ctx.alert(now, f"KILL SWITCH: equity {eq:.2f} is {(1 - eq / st['high']) * 100:.1f}% below its high {st['high']:.2f}. All paper positions closed. Waiting for you.")
        st["last_run"] = now.isoformat()
        save_state(ctx, st)
        return st

    # 3. daily loss limit
    if eq <= st["day_start_equity"] * (1 - cfg["daily_loss_limit"]) and st["entries_blocked_day"] != today:
        st["entries_blocked_day"] = today
        ctx.alert(now, f"Daily loss limit hit ({(1 - eq / st['day_start_equity']) * 100:.1f}%). No new entries until the next UTC day.")

    # 4. daily processing: closed daily bars only
    if st["last_daily"] != today and now.hour >= 1:
        _daily(ctx, st, src, now, today0, today)

    st["last_run"] = now.isoformat()
    save_state(ctx, st)
    return st


def _daily(ctx, st, src, now, today0, today):
    cfg = ctx.cfg
    strategies = enabled_strategies(cfg)
    open_bar = {}
    D = {}
    for c in cfg["coins"]:
        try:
            D[c] = src.daily(c, now)
            h = src.hourly(c, today0, now)
            if len(h) and h.index[0] == today0:
                open_bar[c] = float(h.open.iloc[0])
        except Exception as e:
            ctx.log(now, f"ERROR data {c}: {type(e).__name__}: {e}")
    # exits and trailing stops on closed bars
    for p in list(st["positions"]):
        d = D.get(p["coin"])
        if d is None or p["coin"] not in open_bar or len(d) < 30:
            continue
        p["bars_held"] += 1
        if p["trailing"]:
            c = float(d.close.iloc[-1])
            p["stop"] = max(p["stop"], c - p["dist"]) if p["side"] == 1 else min(p["stop"], c + p["dist"])
        rule = EXITS.get(p["strat"])
        by_rule = bool(rule and rule(d, p))
        by_hold = bool(p["max_hold"] and p["bars_held"] >= p["max_hold"])
        if by_rule or by_hold:
            close_pos(ctx, st, p, open_bar[p["coin"]], today0, "exit rule" if by_rule else "max hold", now)
    # entries
    if st["entries_blocked_day"] == today:
        ctx.log(now, "No new entries today: daily loss limit")
    else:
        blackouts = parse_blackouts(ctx)
        mins = cfg["blackout_minutes"]
        if any(abs((today0 - b).total_seconds()) <= mins * 60 for b in blackouts):
            ctx.log(now, "No new entries: event blackout")
        else:
            regime = regime_at(src, now)
            found = 0
            for strat in strategies:
                meta = cfg["strategies"][strat]
                for c in cfg["coins"]:
                    d = D.get(c)
                    if d is None or len(d) < 120 or c not in open_bar:
                        continue
                    if any(p["coin"] == c for p in st["positions"]):
                        continue
                    side = SIGNALS[strat](d, meta)
                    if side == 0 or (side == -1 and not cfg.get("allow_short", True)):
                        continue
                    found += 1
                    if len(st["positions"]) >= cfg["max_open"]:
                        ctx.log(now, f"SKIP {strat} {c}: {cfg['max_open']} positions already open")
                        continue
                    open_pos(ctx, st, src, now, strat, c, side, open_bar[c], _atr14(d), today0, regime)
            if not strategies:
                ctx.log(now, "No trade now: no strategy is approved (shadow mode off).")
            elif found == 0:
                ctx.log(now, "No trade now: no signals today.")
    st["last_daily"] = today


# ------------------------------------------------------------------ health + CLI
def health(ctx, src, now):
    st = load_state(ctx)
    now = pd.Timestamp(now)
    out = []
    if st["last_run"] is None:
        out.append("HEARTBEAT: never ran")
    else:
        age = (now - pd.Timestamp(st["last_run"])).total_seconds() / 60
        lim = ctx.cfg.get("heartbeat_max_minutes", 90)
        out.append(f"HEARTBEAT: last run {age:.0f} min ago {'OK' if age <= lim else f'PROBLEM (older than {lim} min)'}")
    out.append(f"MODE: PAPER | killed: {st['killed']} | open positions: {len(st['positions'])}")
    nostop = [p["id"] for p in st["positions"] if not np.isfinite(p.get("stop", float('nan')))]
    out.append("STOPS: every open position has a stop" if not nostop else f"STOPS: MISSING on {nostop}")
    eq = mark_equity(ctx, st, src, now) if src else st["cash"]
    out.append(f"EQUITY: {eq:.2f} (high {st['high']:.2f}, drawdown {(1 - eq / st['high']) * 100:.1f}%)")
    errs = 0
    for f in sorted(ctx.logs.glob("*.log"))[-2:]:
        errs += sum(1 for line in open(f) if "ERROR" in line or "ALERT" in line)
    out.append(f"ERRORS/ALERTS in the last 2 log files: {errs}")
    n = sum(1 for _ in open(ctx.trades)) - 1 if ctx.trades.exists() else 0
    out.append(f"CLOSED PAPER TRADES: {max(n, 0)} (no verdict under {ctx.cfg['min_trades_for_verdict']})")
    print("\n".join(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--health", action="store_true")
    ap.add_argument("--resume", action="store_true")
    here = Path(__file__).resolve().parent
    ap.add_argument("--root", default=str(here.parent if here.name == "bot" else here))
    a = ap.parse_args()
    ctx = Ctx(a.root)
    now = pd.Timestamp.now(tz="UTC")
    if a.resume:
        st = load_state(ctx)
        st["killed"], st["high"] = False, st["cash"]
        save_state(ctx, st)
        ctx.log(now, "Kill switch cleared by user. High-water mark reset to current equity.")
        return
    try:
        src = OKXSource(ctx.cfg["coins"])
    except Exception as e:
        ctx.alert(now, f"Cannot connect to the exchange: {type(e).__name__}: {e}")
        sys.exit(1)
    if a.health:
        health(ctx, src, now)
    else:
        run_once(ctx, src, now)


if __name__ == "__main__":
    main()
