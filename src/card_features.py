"""Lógica ÚNICA das features por cartão, usada no ingest (Feature Store) e no Lambda (Fase 4).

Estado de um cartão (o que se guarda no Feature Store):
    last_ts   epoch (s) da última transação
    n_total   nº de transações até agora
    sum_total soma dos montantes até agora
    recent    [[epoch, montante], ...] das últimas 7 dias (para recalcular as janelas)

As regras replicam o preprocess.py: janelas [t-w, t) (sem a transação atual),
cartão novo -> secs_since_last=1e7 e amt_prev_mean=mediana global dos montantes.
"""
import datetime as dt
import json
import math

WINDOWS = {"1h": 3600, "24h": 86400, "7d": 7 * 86400}
HORIZON = WINDOWS["7d"]
COLD_SECS = 1e7


def new_state():
    return {"last_ts": None, "n_total": 0, "sum_total": 0.0, "recent": []}


def history_features(state, ts, amt, amt_median):
    """Features que dependem do histórico do cartão, para uma transação em `ts` com `amt`."""
    n = state["n_total"]
    secs = COLD_SECS if state["last_ts"] is None else float(ts - state["last_ts"])
    prev_mean = state["sum_total"] / n if n > 0 else float(amt_median)
    out = {"secs_since_last": secs, "amt_prev_mean": prev_mean,
           "amt_ratio": amt / prev_mean}
    for name, w in WINDOWS.items():
        vals = [a for t, a in state["recent"] if ts - w <= t < ts]
        out[f"n_{name}"] = float(len(vals))
        out[f"sum_{name}"] = float(sum(vals))
    return out


def update_state(state, ts, amt):
    """Estado do cartão DEPOIS de a transação ser processada (chamar a seguir à decisão)."""
    recent = [[t, a] for t, a in state["recent"] if t >= ts - HORIZON] + [[ts, amt]]
    return {"last_ts": ts, "n_total": state["n_total"] + 1,
            "sum_total": state["sum_total"] + amt, "recent": recent}


# --- conversão de/para o registo do Feature Store -----------------------------------------
def to_record(cc_num, state, event_time):
    return {"cc_num": str(cc_num), "event_time": float(event_time),
            "last_ts": float(state["last_ts"]), "n_total": int(state["n_total"]),
            "sum_total": float(state["sum_total"]),
            "recent_tx": json.dumps(state["recent"], separators=(",", ":"))}


def state_from_record(record):
    """`record` = lista [{'FeatureName':..,'ValueAsString':..}] do GetRecord; vazia -> cartão novo."""
    if not record:
        return new_state()
    r = {x["FeatureName"]: x["ValueAsString"] for x in record}
    return {"last_ts": float(r["last_ts"]), "n_total": int(r["n_total"]),
            "sum_total": float(r["sum_total"]), "recent": json.loads(r["recent_tx"])}


# --- features da própria transação (não dependem do histórico) ---------------------------
NIGHT_HOURS = {22, 23, 0, 1, 2, 3}
TIME_FMT = "%Y-%m-%d %H:%M:%S"


def parse_time(s):
    return dt.datetime.strptime(s, TIME_FMT)  # sem fuso, tal como no dataset


def to_epoch(t):
    """Epoch (s) tratando a hora do dataset como UTC (igual ao ingest_features.py)."""
    return int(t.replace(tzinfo=dt.timezone.utc).timestamp())


def haversine_km(lat1, lon1, lat2, lon2):
    a1, o1, a2, o2 = map(math.radians, (lat1, lon1, lat2, lon2))
    x = math.sin((a2 - a1) / 2) ** 2 + math.cos(a1) * math.cos(a2) * math.sin((o2 - o1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(x))


def static_features(tx):
    """Mesmas regras do preprocess.py para as colunas que só dependem da transação."""
    t = parse_time(tx["trans_date_trans_time"])
    dob = dt.datetime.strptime(tx["dob"], "%Y-%m-%d")
    amt = float(tx["amt"])
    return {
        "amt": amt, "log_amt": math.log1p(amt),
        "category": tx["category"], "gender": tx["gender"], "state": tx["state"],
        "city_pop": int(tx["city_pop"]),
        "age": round((t - dob).days / 365.25, 1),
        "hour": t.hour, "dow": t.weekday(), "is_night": int(t.hour in NIGHT_HOURS),
        "dist_km": haversine_km(float(tx["lat"]), float(tx["long"]),
                                float(tx["merch_lat"]), float(tx["merch_long"])),
    }


def full_features(tx, state, amt_median):
    """Vetor completo que o modelo espera (menos a ordem, que vem do model_meta.json)."""
    f = static_features(tx)
    ts = to_epoch(parse_time(tx["trans_date_trans_time"]))
    f.update(history_features(state, ts, f["amt"], amt_median))
    return f
