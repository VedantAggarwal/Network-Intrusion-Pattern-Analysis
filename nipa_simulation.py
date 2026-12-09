"""
NIPA - Network Intrusion Pattern Analysis Using Data Science
Streamlit simulation of the ten-phase architecture.

Run with:   pip install streamlit pandas numpy scikit-learn
            streamlit run nipa_simulation.py

What it does
  Phase 1-2  generates NSL-KDD-style traffic (synthetic) + log context, engineers features, selects 15
  Phase 3    simple EDA (class mix, correlations, PCA view)
  Phase 4    trains and compares ML models + an autoencoder (MLP) for anomaly scoring
  Phase 5    hybrid engine: signature rules + anomaly evidence fused into a risk score (Eq. 5.1 / 5.2)
  Phase 6    multi-class threat classification + severity
  Phase 7    explainability (permutation importance + per-alert occlusion explanation)
  Phase 8    live SOC dashboard (start / pause / step / reset)
  Phase 9    alerts, incidents, recommended actions, dry-run notifications
  Phase 10   simulated analyst feedback, PSI drift detection, guarded retraining
  Export     download trained models (pickle), alerts and incidents (CSV), registry (JSON)

Everything is simulated and runs offline; no dataset download is needed.
"""
import io
import json
import os
import pickle
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="NIPA Simulation", page_icon="🛡️", layout="wide")

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
CLASSES = ["Normal", "DoS", "Probe", "Brute Force", "Insider Threat"]
CAT_SEVERITY = {"Normal": "Low", "Probe": "Low", "Brute Force": "Medium",
                "Insider Threat": "Medium", "DoS": "High", "Suspicious": "Medium"}
SEV_ORDER = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
PROTOS = ["tcp", "udp", "icmp"]
SERVICES = ["http", "ftp", "ssh", "smtp", "dns", "other"]
FLAGS = ["SF", "S0", "REJ", "RSTO"]
ATTACKER_POOL = [f"203.0.113.{i}" for i in range(1, 26)]
BLACKLIST = set(ATTACKER_POOL[:18]) | {"192.0.2.50", "192.0.2.51", "192.0.2.52"}
SIM_START = datetime(2026, 11, 16, 9, 0, 0)
ACTIONS = {
    "DoS": ["Block IP", "Terminate sessions", "Forward to SIEM", "Create ticket"],
    "Probe": ["Block IP", "Monitor sources", "Check IOC feed", "Create ticket"],
    "Brute Force": ["Block IP", "Review firewall rejects", "Force credential reset", "Create ticket"],
    "Insider Threat": ["Quarantine host", "Review access logs", "Forward to SIEM", "Create ticket"],
    "Suspicious": ["Monitor sources", "Create ticket"],
}
NEEDS_APPROVAL = {"Quarantine host", "Terminate sessions", "Force credential reset"}
RAW_NUM = ["count", "srv_count", "serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate",
           "dst_host_count", "dst_host_srv_count", "failed_logins", "logged_in", "hot"]
ALL_FEATURES = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes"] + RAW_NUM + \
               ["total_bytes", "byte_rate", "byte_asymmetry"]

FEATURE_DESC = {
    "duration": "Length of the connection in seconds (log scale). Scans and floods are short; insider transfers are long.",
    "protocol_type": "Transport protocol (tcp, udp, icmp), encoded. ICMP floods stand out.",
    "service": "Network service targeted (http, ftp, ssh, smtp, dns, other), encoded. Brute force targets ssh/ftp.",
    "flag": "Connection status (SF normal, S0 no reply, REJ rejected, RSTO reset), encoded. S0/REJ suggest floods or scans.",
    "src_bytes": "Bytes sent from source to destination (log scale). Very large for data exfiltration.",
    "dst_bytes": "Bytes sent back from destination to source (log scale). Near zero in floods.",
    "count": "Connections to the same host in a short window. Very high in DoS, raised in scans.",
    "srv_count": "Connections to the same service in a short window. Shows repeated hits on one service.",
    "serror_rate": "Share of connections with SYN errors. High in SYN-flood DoS.",
    "rerror_rate": "Share of connections rejected (REJ errors). Raised in scans and brute force.",
    "same_srv_rate": "Share of connections going to the same service. High in floods, low in scans.",
    "diff_srv_rate": "Share of connections going to different services. High in port scans and probes.",
    "dst_host_count": "Number of connections to the destination host. High when many hosts or ports are hit.",
    "dst_host_srv_count": "Connections to the same service on the destination host. Low in floods and scans.",
    "failed_logins": "Number of failed login attempts. Key signal for brute force.",
    "logged_in": "1 if the login succeeded, 0 otherwise. Insider activity is always logged in.",
    "hot": "Count of sensitive-access indicators (e.g. sensitive files or directories). High for insiders.",
    "total_bytes": "src_bytes + dst_bytes (log scale). Overall traffic volume of the flow.",
    "byte_rate": "Total bytes per second of the flow (log scale). Shows how fast data moves.",
    "byte_asymmetry": "(src - dst) / total bytes. Near +1 means mostly outbound, near -1 mostly inbound.",
}

# --------------------------------------------------------------------------------------
# Phase 1: traffic generator (NSL-KDD-like, synthetic)
# --------------------------------------------------------------------------------------
def _ch(rng, opts, probs, m):
    return rng.choice(opts, size=m, p=np.array(probs) / np.sum(probs))


def _profile(cls, m, rng):
    """Raw feature columns for m records of one class."""
    d = {}
    if cls == "Normal":
        d["duration"] = rng.exponential(8, m)
        d["protocol_type"] = _ch(rng, PROTOS, [.8, .15, .05], m)
        d["service"] = _ch(rng, SERVICES, [.45, .05, .05, .10, .20, .15], m)
        d["flag"] = _ch(rng, FLAGS, [.93, .02, .03, .02], m)
        d["src_bytes"] = rng.lognormal(6.5, 1.5, m)
        d["dst_bytes"] = rng.lognormal(7.5, 1.8, m)
        d["count"] = rng.poisson(8, m) + 1
        d["srv_count"] = rng.poisson(6, m) + 1
        d["serror_rate"] = rng.beta(1, 30, m)
        d["rerror_rate"] = rng.beta(1, 30, m)
        d["same_srv_rate"] = rng.beta(8, 1.5, m)
        d["diff_srv_rate"] = rng.beta(1, 15, m)
        d["dst_host_count"] = rng.integers(10, 255, m)
        d["dst_host_srv_count"] = rng.integers(30, 255, m)
        d["failed_logins"] = rng.poisson(0.05, m)
        d["logged_in"] = rng.binomial(1, .7, m)
        d["hot"] = rng.poisson(0.1, m)
    elif cls == "DoS":
        d["duration"] = rng.exponential(0.3, m)
        d["protocol_type"] = _ch(rng, PROTOS, [.75, .05, .20], m)
        d["service"] = _ch(rng, SERVICES, [.3, 0, 0, 0, .1, .6], m)
        d["flag"] = _ch(rng, FLAGS, [.1, .8, .05, .05], m)
        d["src_bytes"] = rng.lognormal(3, 2, m)
        d["dst_bytes"] = rng.lognormal(1, 1, m)
        d["count"] = rng.integers(150, 512, m)
        d["srv_count"] = rng.integers(150, 512, m)
        d["serror_rate"] = rng.beta(15, 1.5, m)
        d["rerror_rate"] = rng.beta(1, 20, m)
        d["same_srv_rate"] = rng.beta(15, 1, m)
        d["diff_srv_rate"] = rng.beta(1, 30, m)
        d["dst_host_count"] = np.full(m, 255)
        d["dst_host_srv_count"] = rng.integers(5, 40, m)
        d["failed_logins"] = np.zeros(m, int)
        d["logged_in"] = np.zeros(m, int)
        d["hot"] = np.zeros(m, int)
    elif cls == "Probe":
        d["duration"] = rng.exponential(0.5, m)
        d["protocol_type"] = _ch(rng, PROTOS, [.6, .1, .3], m)
        d["service"] = _ch(rng, SERVICES, [1, 1, 1, 1, 1, 3], m)
        d["flag"] = _ch(rng, FLAGS, [.2, .3, .4, .1], m)
        d["src_bytes"] = rng.lognormal(2.5, 1.5, m)
        d["dst_bytes"] = rng.lognormal(2, 1.5, m)
        d["count"] = rng.poisson(40, m) + 5
        d["srv_count"] = rng.poisson(5, m) + 1
        d["serror_rate"] = rng.beta(3, 5, m)
        d["rerror_rate"] = rng.beta(4, 4, m)
        d["same_srv_rate"] = rng.beta(1.5, 6, m)
        d["diff_srv_rate"] = rng.beta(6, 3, m)
        d["dst_host_count"] = rng.integers(100, 255, m)
        d["dst_host_srv_count"] = rng.integers(1, 25, m)
        d["failed_logins"] = np.zeros(m, int)
        d["logged_in"] = np.zeros(m, int)
        d["hot"] = np.zeros(m, int)
    elif cls == "Brute Force":
        d["duration"] = rng.exponential(2, m)
        d["protocol_type"] = _ch(rng, PROTOS, [.95, .05, 0], m)
        d["service"] = _ch(rng, SERVICES, [0, .4, .5, 0, 0, .1], m)
        d["flag"] = _ch(rng, FLAGS, [.6, 0, .25, .15], m)
        d["src_bytes"] = rng.lognormal(5.5, .8, m)
        d["dst_bytes"] = rng.lognormal(5, .8, m)
        d["count"] = rng.poisson(25, m) + 5
        d["srv_count"] = rng.poisson(22, m) + 3
        d["serror_rate"] = rng.beta(1, 25, m)
        d["rerror_rate"] = rng.beta(2, 10, m)
        d["same_srv_rate"] = rng.beta(12, 1.2, m)
        d["diff_srv_rate"] = rng.beta(1, 20, m)
        d["dst_host_count"] = rng.integers(20, 120, m)
        d["dst_host_srv_count"] = rng.integers(20, 120, m)
        d["failed_logins"] = rng.poisson(6, m) + 2
        d["logged_in"] = rng.binomial(1, .1, m)
        d["hot"] = rng.poisson(0.2, m)
    else:  # Insider Threat
        d["duration"] = rng.exponential(300, m)
        d["protocol_type"] = _ch(rng, PROTOS, [.9, .1, 0], m)
        d["service"] = _ch(rng, SERVICES, [.2, .4, 0, .2, 0, .2], m)
        d["flag"] = _ch(rng, FLAGS, [.97, 0, .01, .02], m)
        d["src_bytes"] = rng.lognormal(11, 1.2, m)
        d["dst_bytes"] = rng.lognormal(6, 1, m)
        d["count"] = rng.poisson(4, m) + 1
        d["srv_count"] = rng.poisson(4, m) + 1
        d["serror_rate"] = rng.beta(1, 40, m)
        d["rerror_rate"] = rng.beta(1, 40, m)
        d["same_srv_rate"] = rng.beta(9, 1.5, m)
        d["diff_srv_rate"] = rng.beta(1, 15, m)
        d["dst_host_count"] = rng.integers(10, 80, m)
        d["dst_host_srv_count"] = rng.integers(10, 80, m)
        d["failed_logins"] = rng.poisson(0.3, m)
        d["logged_in"] = np.ones(m, int)
        d["hot"] = rng.poisson(6, m) + 1
    return pd.DataFrame(d)


def gen_traffic(n, rng, attack_ratio=0.45, drift=0.0, t0=None, span=60):
    """Generate n records. `drift` (0..1) makes attacks imitate normal traffic (evasion)."""
    t0 = t0 or SIM_START
    mix = [1 - attack_ratio] + [attack_ratio * w for w in (.45, .25, .15, .15)]
    labels = rng.choice(CLASSES, size=n, p=mix)
    df = pd.DataFrame(index=range(n), columns=list(_profile("Normal", 1, rng).columns), dtype=object)
    for c in CLASSES:
        idx = np.where(labels == c)[0]
        if len(idx):
            df.loc[idx, :] = _profile(c, len(idx), rng).values
    cols_num = ["duration", "src_bytes", "dst_bytes"] + RAW_NUM
    for c in cols_num:
        df[c] = df[c].astype(float)
    # stealthy attacks (always a few) + evasion drift: blend attack features towards normal
    is_attack = labels != "Normal"
    alpha = np.where(is_attack, 0.0, 0.0)
    stealth = is_attack & (rng.random(n) < 0.06)
    alpha[stealth] = 0.5
    alpha = np.clip(alpha + np.where(is_attack, drift, 0.0), 0, 1)
    norm = _profile("Normal", n, rng)
    for c in cols_num:
        df[c] = (1 - alpha) * df[c] + alpha * norm[c].astype(float)
    swap = rng.random(n) < alpha
    for c in ["protocol_type", "service", "flag"]:
        df.loc[swap, c] = norm.loc[swap, c]
    for c in ["serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate"]:
        df[c] = df[c].clip(0, 1)
    for c in ["count", "srv_count", "dst_host_count", "dst_host_srv_count", "failed_logins", "logged_in", "hot"]:
        df[c] = df[c].round().astype(int)
    df["src_bytes"] = df["src_bytes"].round().astype(int)
    df["dst_bytes"] = df["dst_bytes"].round().astype(int)
    # context: IPs and timestamps (log sources in the report are generated the same way)
    src = np.where(
        labels == "Insider Threat", [f"10.0.5.{i}" for i in rng.integers(2, 30, n)],
        np.where(is_attack, rng.choice(ATTACKER_POOL, n),
                 np.where(rng.random(n) < .6, [f"10.0.{a}.{b}" for a, b in zip(rng.integers(0, 4, n), rng.integers(2, 250, n))],
                          [f"192.0.2.{i}" for i in rng.integers(1, 100, n)])))
    df["src_ip"] = src
    df["dst_ip"] = [f"10.0.1.{i}" for i in rng.integers(2, 40, n)]
    df["timestamp"] = [t0 + timedelta(seconds=float(s)) for s in np.sort(rng.uniform(0, span, n))]
    df["label"] = labels
    df["is_attack"] = is_attack.astype(int)
    return df


# --------------------------------------------------------------------------------------
# Phase 2: feature engineering and preparation
# --------------------------------------------------------------------------------------
def build_features(df):
    f = pd.DataFrame(index=df.index)
    f["duration"] = np.log1p(df["duration"].astype(float))
    f["protocol_type"] = df["protocol_type"].map({p: i for i, p in enumerate(PROTOS)}).astype(float)
    f["service"] = df["service"].map({p: i for i, p in enumerate(SERVICES)}).astype(float)
    f["flag"] = df["flag"].map({p: i for i, p in enumerate(FLAGS)}).astype(float)
    f["src_bytes"] = np.log1p(df["src_bytes"].astype(float))
    f["dst_bytes"] = np.log1p(df["dst_bytes"].astype(float))
    for c in RAW_NUM:
        f[c] = df[c].astype(float)
    tot = df["src_bytes"].astype(float) + df["dst_bytes"].astype(float)
    f["total_bytes"] = np.log1p(tot)
    f["byte_rate"] = np.log1p(tot / (df["duration"].astype(float) + 1))
    f["byte_asymmetry"] = (df["src_bytes"].astype(float) - df["dst_bytes"].astype(float)) / (tot + 1)
    return f[ALL_FEATURES]


def prep(df, sys):
    """Raw dataframe -> scaled, selected feature DataFrame."""
    f = build_features(df)[sys["selected"]]
    return pd.DataFrame(sys["scaler"].transform(f), columns=sys["selected"], index=df.index)


# --------------------------------------------------------------------------------------
# Phase 5: hybrid engine
# --------------------------------------------------------------------------------------
RULES = {
    "syn_flood_dos": (lambda d: (d.serror_rate > .8) & (d["count"] > 100), .90),
    "icmp_flood_smurf": (lambda d: (d.protocol_type == "icmp") & (d["count"] > 200), .85),
    "port_scan_probe": (lambda d: (d.diff_srv_rate > .5) & (d.dst_host_count > 100), .80),
    "brute_force_login": (lambda d: d.failed_logins >= 3, .70),
    "rejected_conn_flood": (lambda d: (d.rerror_rate > .6) & (d["count"] > 20), .70),
    "threat_intel_correlation": (lambda d: d.src_ip.isin(BLACKLIST), .60),
}


def signature_scores(df):
    hits = pd.DataFrame({k: fn(df).astype(bool) for k, (fn, _) in RULES.items()}, index=df.index)
    conf = np.vstack([hits[k].values * RULES[k][1] for k in RULES]).max(axis=0)
    names = hits.apply(lambda r: ",".join(k for k in RULES if r[k]), axis=1)
    return conf, names


def compute_scores(df, X, sys, model):
    p = model.predict_proba(X)[:, 1]
    err = ((sys["ae"].predict(X) - X.values) ** 2).mean(axis=1)
    s_stat = 1 - np.exp(-err / sys["ae_thr"])
    s_beh = np.clip(.30 * df.serror_rate + .20 * np.minimum(df.failed_logins / 5, 1) +
                    .20 * np.minimum(df["count"] / 150, 1) + .15 * df.diff_srv_rate +
                    .15 * np.minimum(df.hot / 5, 1), 0, 1).values
    s_sig, rules = signature_scores(df)
    s_anom = .5 * p + .3 * s_stat + .2 * s_beh          # Eq. 5.2
    score = .3 * s_sig + .7 * s_anom                    # Eq. 5.1
    return dict(p_ml=p, s_stat=s_stat, s_beh=s_beh, s_sig=s_sig, rules=rules.values,
                s_anom=s_anom, score=score)


def risk_level(score):
    return pd.cut(score, [-1, .30, .60, .85, 2], labels=["Low", "Medium", "High", "Critical"],
                  right=False).astype(str)


def detect(df, sys, thr):
    X = prep(df, sys)
    out = df.copy()
    for k, v in compute_scores(df, X, sys, sys["prod_model"]).items():
        out[k] = v
    out["pred"] = np.where(out.score >= thr, "Intrusion", "Normal")
    out["risk"] = risk_level(out.score.values)
    cls = sys["mc_model"].predict(X)
    cat = np.where(out.pred == "Intrusion", np.where(cls == "Normal", "Suspicious", cls), "Normal")
    out["category"] = cat
    out["severity"] = [max(CAT_SEVERITY.get(c, "Medium"), r, key=SEV_ORDER.get) if p == "Intrusion" else "-"
                       for c, r, p in zip(cat, out.risk, out.pred)]
    return out


# --------------------------------------------------------------------------------------
# Phases 3, 4, 6, 7: build the whole trained system
# --------------------------------------------------------------------------------------
def _metrics(y, pred, prob):
    return dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred, zero_division=0), F1=f1_score(y, pred, zero_division=0),
                ROC_AUC=roc_auc_score(y, prob))


@st.cache_resource(show_spinner="Building NIPA system (phases 1-7)...")
def build_system(n, seed):
    rng = np.random.default_rng(seed)
    df = gen_traffic(n, rng, attack_ratio=0.47)
    feats = build_features(df)
    tr_idx, te_idx = train_test_split(df.index, test_size=.25, stratify=df.label, random_state=seed)
    df_tr, df_te = df.loc[tr_idx].reset_index(drop=True), df.loc[te_idx].reset_index(drop=True)
    F_tr, F_te = feats.loc[tr_idx].reset_index(drop=True), feats.loc[te_idx].reset_index(drop=True)
    y_tr, y_te = df_tr.is_attack.values, df_te.is_attack.values

    # Phase 2: feature selection (mutual information, top 15) and scaling
    mi = pd.Series(mutual_info_classif(F_tr, y_tr, random_state=seed), index=ALL_FEATURES).sort_values(ascending=False)
    selected = list(mi.index[:15])
    scaler = StandardScaler().fit(F_tr[selected])
    X_tr = pd.DataFrame(scaler.transform(F_tr[selected]), columns=selected)
    X_te = pd.DataFrame(scaler.transform(F_te[selected]), columns=selected)

    # Phase 4: model comparison
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=seed),
        "Random Forest": RandomForestClassifier(150, random_state=seed, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=seed),
        "ANN (MLP)": MLPClassifier((32, 16), max_iter=300, random_state=seed),
    }
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(n_estimators=150, random_state=seed, verbose=-1)
    except Exception:
        pass
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=150, random_state=seed, eval_metric="logloss")
    except Exception:
        pass
    rows = []
    for name, m in models.items():
        t = time.time(); m.fit(X_tr, y_tr); tt = time.time() - t
        t = time.time(); prob = m.predict_proba(X_te)[:, 1]; lat = (time.time() - t) / len(X_te) * 1000
        rows.append(dict(Model=name, **_metrics(y_te, (prob >= .5).astype(int), prob),
                         Train_s=tt, Latency_ms_per_record=lat))
    # autoencoder on normal traffic only (anomaly detector)
    ae = MLPRegressor(hidden_layer_sizes=(8,), max_iter=400, random_state=seed).fit(X_tr[y_tr == 0], X_tr[y_tr == 0])
    err_n = ((ae.predict(X_tr[y_tr == 0]) - X_tr[y_tr == 0].values) ** 2).mean(axis=1)
    ae_thr = float(np.quantile(err_n, .95))
    err_te = ((ae.predict(X_te) - X_te.values) ** 2).mean(axis=1)
    rows.append(dict(Model="Autoencoder (anomaly)", **_metrics(y_te, (err_te > ae_thr).astype(int), err_te),
                     Train_s=np.nan, Latency_ms_per_record=np.nan))
    comp = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    best = comp[comp.Model.isin(models)].iloc[0].Model

    # Phase 6: multi-class classifier
    mc = RandomForestClassifier(200, random_state=seed, n_jobs=-1).fit(X_tr, df_tr.label)
    mc_pred = mc.predict(X_te)
    mc_rep = pd.DataFrame({c: dict(
        Precision=precision_score(df_te.label, mc_pred, labels=[c], average="macro", zero_division=0),
        Recall=recall_score(df_te.label, mc_pred, labels=[c], average="macro", zero_division=0),
        F1=f1_score(df_te.label, mc_pred, labels=[c], average="macro", zero_division=0),
        Records=int((df_te.label == c).sum()), Severity=CAT_SEVERITY[c]) for c in CLASSES}).T

    sys = dict(selected=selected, scaler=scaler, models=models, comparison=comp, mi=mi,
               prod_name=best, prod_model=models[best], mc_model=mc, mc_report=mc_rep, ae=ae, ae_thr=ae_thr,
               df_train=df_tr, df_test=df_te, X_train=X_tr, X_test=X_te, y_train=y_tr, y_test=y_te,
               medians=X_tr[y_tr == 0].median(), version="v1.0", seed=seed)

    # Phase 5: compare detectors on the test set
    sc = compute_scores(df_te, X_te, sys, sys["prod_model"])
    thr = 0.45
    sig = sc["s_sig"] > 0
    det = {"Signature only": sig, "Anomaly only (S_anom >= 0.5)": sc["s_anom"] >= .5,
           "Hybrid, OR fusion": sig | (sc["s_anom"] >= .5), "Hybrid, weighted fusion": sc["score"] >= thr}
    probs = {"Signature only": sc["s_sig"], "Anomaly only (S_anom >= 0.5)": sc["s_anom"],
             "Hybrid, OR fusion": np.maximum(sc["s_sig"], sc["s_anom"]), "Hybrid, weighted fusion": sc["score"]}
    sys["hybrid_cmp"] = pd.DataFrame({k: _metrics(y_te, v.astype(int), probs[k]) for k, v in det.items()}).T
    sys["sig_table"] = pd.DataFrame({
        k: dict(Hit_rate=float(fn(df_te).mean()), Precision_alone=float(df_te.is_attack[fn(df_te)].mean())
                if fn(df_te).any() else np.nan) for k, (fn, _) in RULES.items()}).T
    sys["ref_score"] = sc["score"]
    sys["ref_X"] = X_te.copy()

    # Phase 7: global explanation + confidence buckets
    sub = np.random.default_rng(seed).choice(len(X_te), min(400, len(X_te)), replace=False)
    pi = permutation_importance(sys["prod_model"], X_te.iloc[sub], y_te[sub], n_repeats=3,
                                random_state=seed, scoring="f1")
    sys["global_imp"] = pd.Series(pi.importances_mean, index=selected).sort_values(ascending=False)
    conf = np.abs(sc["score"] - thr)
    bucket = pd.cut(conf, [-1, .15, .30, 2], labels=["Low", "Medium", "High"])
    correct = ((sc["score"] >= thr).astype(int) == y_te)
    sys["conf_table"] = pd.DataFrame({"Records": pd.Series(bucket).value_counts(),
                                      "Accuracy": pd.Series(correct).groupby(bucket).mean()}).reindex(["High", "Medium", "Low"])
    return sys


def explain_local(row_df, sys):
    """Occlusion explanation: probability drop when a feature is replaced by its normal-traffic median."""
    x = prep(row_df, sys)
    model = sys["prod_model"]
    base = float(model.predict_proba(x)[0, 1])
    contrib = {}
    for c in sys["selected"]:
        x2 = x.copy(); x2[c] = sys["medians"][c]
        contrib[c] = base - float(model.predict_proba(x2)[0, 1])
    return base, pd.Series(contrib).sort_values(key=np.abs, ascending=False)


# --------------------------------------------------------------------------------------
# Phase 9: incidents
# --------------------------------------------------------------------------------------
def build_incidents(alerts):
    if alerts.empty:
        return pd.DataFrame()
    a = alerts.copy()
    a["window"] = pd.to_datetime(a.timestamp).dt.floor("15min")
    inc = a.groupby(["category", "window"]).agg(
        alerts=("score", "size"), avg_score=("score", "mean"),
        max_severity=("severity", lambda s: max(s, key=SEV_ORDER.get)),
        top_source=("src_ip", lambda s: s.value_counts().index[0]), sources=("src_ip", "nunique")).reset_index()
    inc = inc.sort_values("window").reset_index(drop=True)
    inc["priority"] = inc.max_severity.map({"Critical": "P1", "High": "P1", "Medium": "P2", "Low": "P3"})
    inc["recommended_actions"] = inc.category.map(lambda c: ", ".join(ACTIONS.get(c, ACTIONS["Suspicious"])))
    inc["needs_approval"] = inc.recommended_actions.apply(lambda s: any(x in s for x in NEEDS_APPROVAL))
    inc.insert(0, "ticket", [f"INC-{i + 1:04d}" for i in range(len(inc))])
    return inc


def dry_run_outbox(inc):
    msgs = []
    for _, r in inc[inc.priority == "P1"].iterrows():
        msgs.append(f"[DRY-RUN e-mail/SMS to soc@example.org] {r.ticket} {r.priority} {r.category}: "
                    f"{r.alerts} alerts, top source {r.top_source}. Suggested: {r.recommended_actions}"
                    + (" (human approval required)" if r.needs_approval else ""))
    return msgs


# --------------------------------------------------------------------------------------
# Phase 10: PSI + feedback loop
# --------------------------------------------------------------------------------------
def psi(ref, cur, bins=10):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_verdict(v):
    return "Stable" if v < .10 else ("Moderate" if v < .25 else "Drift alert")


def bootstrap_gain(y, p_new, p_old, n=200, seed=0):
    rng = np.random.default_rng(seed); g = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        g.append(f1_score(y[i], p_new[i], zero_division=0) - f1_score(y[i], p_old[i], zero_division=0))
    return float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def run_feedback(sys, hist, min_gain, max_reg, analyst_err=.05, seed=7):
    rng = np.random.default_rng(seed)
    out = {}
    alerts, non = hist[hist.pred == "Intrusion"], hist[hist.pred == "Normal"]
    rev = alerts.sample(min(150, len(alerts)), random_state=seed)
    aud = non.sample(min(80, len(non)), random_state=seed)

    def verdict(truth):
        flip = rng.random(len(truth)) < analyst_err
        return np.where(flip, 1 - truth, truth)

    v_rev, v_aud = verdict(rev.is_attack.values), verdict(aud.is_attack.values)
    out["review"] = pd.DataFrame({
        "Quantity": ["Alerts reviewed", "Estimated alert precision (analyst)", "True alert precision (simulation)",
                     "Non-alerts audited", "Estimated missed-intrusion rate (audit)", "True missed-intrusion rate"],
        "Value": [len(rev), v_rev.mean(), rev.is_attack.mean(), len(aud), v_aud.mean(), aud.is_attack.mean()]})
    # challenger: retrain on original data + analyst-labelled recent records (upweighted by repetition)
    recent = hist.tail(1200).sample(frac=1, random_state=seed)
    n_fb = min(400, int(len(recent) * .6))
    fb, hold = recent.iloc[:n_fb], recent.iloc[n_fb:]
    X_fb = prep(fb, sys); y_fb = verdict(fb.is_attack.values)
    Xc = pd.concat([sys["X_train"]] + [X_fb] * 3, ignore_index=True)
    yc = np.concatenate([sys["y_train"]] + [y_fb] * 3)
    chall = clone(sys["prod_model"]).fit(Xc, yc)
    Xh, yh = prep(hold, sys), hold.is_attack.values
    p_old, p_new = sys["prod_model"].predict(Xh), chall.predict(Xh)
    f_old, f_new = f1_score(yh, p_old, zero_division=0), f1_score(yh, p_new, zero_division=0)
    c_old = f1_score(sys["y_test"], sys["prod_model"].predict(sys["X_test"]))
    c_new = f1_score(sys["y_test"], chall.predict(sys["X_test"]))
    lo, hi = bootstrap_gain(yh, p_new, p_old)
    gain, reg = f_new - f_old, c_old - c_new
    ok = gain >= min_gain and lo > 0 and reg <= max_reg
    out.update(challenger=chall, gain=gain, ci=(lo, hi), regression=reg, promote=ok, n_fb=n_fb,
               table=pd.DataFrame({"Production": [f_old, c_old], "Challenger": [f_new, c_new]},
                                  index=["F1 on recent (drifted) holdout", "F1 on clean test set"]))
    out["reasons"] = [("PASS" if gain >= min_gain else "FAIL") + f" - F1 gain {gain:+.3f} (need >= {min_gain})",
                      ("PASS" if lo > 0 else "FAIL") + f" - 95% bootstrap interval of gain {lo:+.3f} to {hi:+.3f} (lower bound must be > 0)",
                      ("PASS" if reg <= max_reg else "FAIL") + f" - clean-data regression {reg:+.3f} (limit {max_reg})"]
    return out


# --------------------------------------------------------------------------------------
# Streamlit state helpers
# --------------------------------------------------------------------------------------
def reset_stream():
    s = st.session_state
    s.hist = pd.DataFrame(); s.tick = 0; s.running = False; s.step_once = False
    s.psi_log = []; s.stream_seed = int(time.time()) % 100000


def init_state():
    s = st.session_state
    defaults = dict(page="Overview", batch_size=200, attack_ratio=0.35, threshold=0.45, tick_delay=0.6,
                    max_ticks=40, drift_on=False, drift_strength=0.7, registry=[], feedback=None)
    for k, v in defaults.items():
        s.setdefault(k, v)
    if "hist" not in s:
        reset_stream()


def load_system(n, seed):
    s = st.session_state
    s.sys = dict(build_system(n, seed))
    s.registry = [dict(version="v1.0", model=s.sys["prod_name"], created=datetime.now().isoformat(timespec="seconds"),
                       status="production", note="initial model")]
    s.feedback = None
    reset_stream()


def process_tick():
    s = st.session_state; sys = s.sys
    rng = np.random.default_rng(s.stream_seed + s.tick)
    t0 = SIM_START + timedelta(minutes=s.tick)
    df = gen_traffic(s.batch_size, rng, s.attack_ratio, drift=s.drift_strength if s.drift_on else 0.0, t0=t0)
    res = detect(df, sys, s.threshold)
    res["tick"] = s.tick
    res["drift_active"] = bool(s.drift_on)
    s.hist = pd.concat([s.hist, res], ignore_index=True).tail(8000).reset_index(drop=True)
    if len(s.hist) >= 200:
        w = s.hist.tail(300)
        Xw = prep(w, sys)
        feat_psi = [psi(sys["ref_X"][c], Xw[c]) for c in sys["selected"]]
        sp = psi(sys["ref_score"], w.score)
        s.psi_log.append(dict(tick=s.tick, score_psi=sp, features_major_drift=int(sum(v > .25 for v in feat_psi))))
    s.tick += 1


def cb_start(): st.session_state.running = True
def cb_stop(): st.session_state.running = False
def cb_step(): st.session_state.step_once = True
def cb_reset(): reset_stream()


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------
def page_overview(sys):
    st.title("🛡️ NIPA: Network Intrusion Pattern Analysis")
    st.caption("A small, fully simulated demo of the ten-phase hybrid and explainable intrusion detection system.")
    st.markdown("""
**How to use this demo**
1. The system is trained automatically on synthetic NSL-KDD-style traffic (change size/seed in the sidebar and rebuild if you like).
2. Open **Models & Hybrid Engine** to see the model comparison, signature rules and fusion results.
3. Open **Live SOC Simulation** and press **Start**. Traffic streams in, the hybrid engine scores it, alerts and incidents appear.
4. Tick **Inject evasion drift** while it runs: attackers start imitating normal traffic, recall falls, and the PSI monitor raises a drift alert.
5. Open **Feedback & Retraining** to run simulated analyst review and the guarded retraining (Phase 10).
6. Open **Export** to download the trained models and the alert/incident files.
""")
    phases = pd.DataFrame({
        "Phase": range(1, 11),
        "Module": ["Data acquisition", "Integration & preprocessing", "EDA & pattern discovery", "Pattern learning (ML/DL)",
                   "Hybrid detection engine", "Threat classification", "Explainable AI", "SOC dashboard",
                   "Alerting & incident response", "Feedback & continuous learning"],
        "In this demo": ["Synthetic traffic + IP/blacklist context", "Feature engineering, mutual-information selection (15), scaling",
                         "Class mix, correlations, PCA view", "5-7 ML models + autoencoder (MLP)",
                         "6 signature rules + ML + autoencoder + behaviour, fused (Eq. 5.1/5.2)",
                         "Random Forest multi-class + severity", "Permutation importance + per-alert occlusion",
                         "Live metrics, timeline, sources, drift chart", "Alerts, 15-min incidents, actions, dry-run outbox",
                         "Analyst simulation, PSI drift, guarded promotion"]})
    st.dataframe(phases, hide_index=True)
    st.info("Everything here is simulated for demonstration. Nothing is executed against a real network, and results "
            "show how the design works rather than real-world performance.")


def page_data(sys):
    st.header("Phases 1-3: Data, features and exploration")
    df = sys["df_train"]
    c1, c2 = st.columns(2)
    c1.subheader("Class distribution (training set)")
    c1.bar_chart(df.label.value_counts())
    c2.subheader("Feature correlation with the intrusion label")
    corr = build_features(df).assign(y=df.is_attack.values).corr()["y"].drop("y").sort_values()
    c2.bar_chart(corr)
    st.subheader("Selected features (mutual information with the label)")
    mi = sys["mi"].rename("mutual_information").to_frame()
    mi["selected"] = mi.index.isin(sys["selected"])
    mi["what it shows"] = [FEATURE_DESC.get(f, "") for f in mi.index]
    st.dataframe(mi, column_config={"what it shows": st.column_config.TextColumn(width="large")})
    st.subheader("PCA view of the selected, scaled features")
    sub = sys["X_train"].sample(min(1200, len(sys["X_train"])), random_state=1)
    comp = PCA(2).fit(sys["X_train"])
    pcs = pd.DataFrame(comp.transform(sub), columns=["PC1", "PC2"], index=sub.index)
    pcs["label"] = sys["df_train"].label.loc[sub.index].values
    st.scatter_chart(pcs, x="PC1", y="PC2", color="label")
    st.caption(f"The first two components explain {comp.explained_variance_ratio_.sum():.1%} of the variance.")
    st.subheader("Sample of the unified dataset")
    st.dataframe(df.head(20))


def page_models(sys):
    st.header("Phases 4-7: Learning, hybrid detection, classification, explanation")
    st.subheader("Phase 4: model comparison (test set)")
    comp = sys["comparison"]
    st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns if c != "Model"}, na_rep="-"),
                 hide_index=True)
    st.bar_chart(comp.set_index("Model")["F1"])
    st.success(f"Production model: **{sys['prod_name']}** ({sys['version']})")

    st.subheader("Phase 5: hybrid detection engine")
    st.markdown("`S = 0.3·S_sig + 0.7·S_anom`, with `S_anom = 0.5·S_ml + 0.3·S_stat + 0.2·S_beh`. "
                "S_stat is the autoencoder reconstruction error and S_beh a behavioural heuristic.")
    st.dataframe(sys["hybrid_cmp"].style.format("{:.3f}"))
    st.write("Signature rules (hit rate and precision when the rule fires alone):")
    st.dataframe(sys["sig_table"].style.format("{:.3f}", na_rep="-"))

    st.subheader("Phase 6: threat classification and severity")
    st.dataframe(sys["mc_report"].style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}),
                 )
    st.caption("Final severity = higher of the category severity and the hybrid risk level (Low / Medium / High / Critical).")

    st.subheader("Phase 7: explainability")
    c1, c2 = st.columns(2)
    c1.write("Global feature importance (permutation, F1 drop)")
    c1.bar_chart(sys["global_imp"])
    c2.write("Confidence buckets of the fused score")
    c2.dataframe(sys["conf_table"].style.format({"Accuracy": "{:.3f}"}, na_rep="-"))
    c2.caption("Per-alert explanations are on the Live SOC page.")


def page_live(sys):
    s = st.session_state
    st.header("Phases 5-9: Live SOC simulation")
    with st.expander("Simulation settings", expanded=not s.running and s.tick == 0):
        a, b, c = st.columns(3)
        a.slider("Records per tick (1 tick = 1 simulated minute)", 50, 500, key="batch_size", step=50)
        a.slider("Max ticks", 10, 120, key="max_ticks")
        b.slider("Share of attack traffic", 0.05, 0.8, key="attack_ratio")
        b.slider("Decision threshold on fused score", 0.20, 0.80, key="threshold", step=0.05)
        c.slider("Seconds between ticks", 0.0, 2.0, key="tick_delay", step=0.1)
        c.slider("Evasion drift strength", 0.1, 1.0, key="drift_strength", step=0.1)
    b1, b2, b3, b4, b5 = st.columns([1, 1, 1, 1, 2])
    b1.button("▶ Start", on_click=cb_start, type="primary", disabled=s.running)
    b2.button("⏸ Pause", on_click=cb_stop, disabled=not s.running)
    b3.button("⏭ Step", on_click=cb_step, disabled=s.running)
    b4.button("↺ Reset", on_click=cb_reset)
    b5.checkbox("Inject evasion drift (attackers imitate normal traffic)", key="drift_on")

    if s.step_once:
        process_tick(); s.step_once = False
    elif s.running:
        if s.tick >= s.max_ticks:
            s.running = False
        else:
            process_tick()

    h = s.hist
    st.progress(min(s.tick / s.max_ticks, 1.0), text=f"Tick {s.tick} / {s.max_ticks} · simulated time "
                f"{(SIM_START + timedelta(minutes=s.tick)).strftime('%H:%M')} · model {sys['version']} ({sys['prod_name']})")
    if h.empty:
        st.info("Press **Start** (or **Step**) to begin streaming traffic through the pipeline.")
        return

    tp = int(((h.pred == "Intrusion") & (h.is_attack == 1)).sum()); fp = int(((h.pred == "Intrusion") & (h.is_attack == 0)).sum())
    fn = int(((h.pred == "Normal") & (h.is_attack == 1)).sum()); tn = int(((h.pred == "Normal") & (h.is_attack == 0)).sum())
    m = st.columns(6)
    m[0].metric("Records processed", f"{len(h):,}")
    m[1].metric("Alerts raised", f"{tp + fp:,}")
    m[2].metric("Detection rate (recall)", f"{tp / max(tp + fn, 1):.1%}")
    m[3].metric("Precision", f"{tp / max(tp + fp, 1):.1%}")
    m[4].metric("False positive rate", f"{fp / max(fp + tn, 1):.1%}")
    m[5].metric("Missed attacks", f"{fn:,}")

    if s.psi_log:
        last = s.psi_log[-1]
        v = psi_verdict(last["score_psi"])
        (st.error if v == "Drift alert" else st.warning if v == "Moderate" else st.success)(
            f"Phase 10 monitor: score PSI = {last['score_psi']:.3f} ({v}), "
            f"{last['features_major_drift']} feature(s) with major drift."
            + (" Open **Feedback & Retraining** to run the guarded retraining." if v == "Drift alert" else ""))

    alerts = h[h.pred == "Intrusion"]
    c1, c2 = st.columns(2)
    c1.subheader("Attack timeline (alerts per tick)")
    if len(alerts):
        c1.bar_chart(alerts.groupby(["tick", "category"]).size().unstack(fill_value=0))
    c2.subheader("Detection rate per tick")
    hit = ((h.pred == "Intrusion") & (h.is_attack == 1)).groupby(h.tick).sum()
    per = pd.DataFrame({"recall": hit / h.is_attack.groupby(h.tick).sum().clip(lower=1),
                        "precision": hit / (h.pred == "Intrusion").groupby(h.tick).sum().clip(lower=1)})
    c2.line_chart(per)

    c3, c4, c5 = st.columns(3)
    c3.subheader("Threat severity")
    c3.bar_chart(alerts.severity.value_counts().reindex(["Low", "Medium", "High", "Critical"], fill_value=0))
    c4.subheader("Top attack sources")
    c4.bar_chart(alerts.src_ip.value_counts().head(8))
    c5.subheader("Drift monitor (score PSI)")
    if s.psi_log:
        c5.line_chart(pd.DataFrame(s.psi_log).set_index("tick")[["score_psi"]])

    st.subheader("Recent alerts")
    cols = ["timestamp", "src_ip", "dst_ip", "category", "severity", "score", "p_ml", "rules", "label"]
    st.dataframe(alerts[cols].tail(12).iloc[::-1].rename(columns={"label": "true_label"}),
                 hide_index=True)

    st.subheader("Phase 7: explain an alert")
    if len(alerts):
        recent = alerts.tail(30).iloc[::-1]
        opts = {f"{r.timestamp:%H:%M:%S} · {r.category} · {r.src_ip} · S={r.score:.2f}": i for i, r in recent.iterrows()}
        pick = st.selectbox("Choose an alert", list(opts))
        base, contrib = explain_local(h.loc[[opts[pick]]], sys)
        e1, e2 = st.columns([2, 1])
        e1.bar_chart(contrib.head(8))
        r = h.loc[opts[pick]]
        e2.write(f"**ML probability:** {base:.2f}  \n**Signature evidence:** {r.s_sig:.2f}  \n"
                 f"**Autoencoder score:** {r.s_stat:.2f}  \n**Behaviour score:** {r.s_beh:.2f}  \n"
                 f"**Rules fired:** {r.rules or 'none'}  \n**Risk:** {r.risk}")
        st.caption("Positive bars pushed the ML score towards 'intrusion' (probability drop when the feature is replaced by a normal-traffic value).")

    st.subheader("Phase 9: incidents and recommended response (dry run)")
    inc = build_incidents(alerts)
    if len(inc):
        st.dataframe(inc, hide_index=True)
        msgs = dry_run_outbox(inc)
        with st.expander(f"Notification outbox (dry run, {len(msgs)} messages)"):
            st.code("\n".join(msgs[:25]) or "No P1 incidents yet.")
        st.caption(f"{len(alerts)} alerts merged into {len(inc)} incidents. Nothing is executed; actions that "
                   "need human approval are flagged.")

    if s.running:
        time.sleep(s.tick_delay)
        st.rerun()


def page_feedback(sys):
    s = st.session_state
    st.header("Phase 10: Feedback and continuous learning")
    h = s.hist
    if len(h) < 400:
        st.info("Run the live simulation first (at least ~400 records, e.g. 3 ticks) so there is traffic to review. "
                "For the drift story: run some ticks, tick **Inject evasion drift**, run more ticks, then come back.")
        return
    st.write(f"Model in production: **{sys['version']} ({sys['prod_name']})**")
    if s.psi_log:
        st.line_chart(pd.DataFrame(s.psi_log).set_index("tick")[["score_psi", "features_major_drift"]])
        st.caption("PSI < 0.10 stable, 0.10-0.25 moderate, above 0.25 major drift.")
    d = h[h.drift_active]
    if len(d):
        cl, dr = h[~h.drift_active], d
        rec = lambda g: ((g.pred == "Intrusion") & (g.is_attack == 1)).sum() / max(g.is_attack.sum(), 1)
        c = st.columns(2)
        c[0].metric("Recall before drift", f"{rec(cl):.1%}" if len(cl) else "-")
        c[1].metric("Recall during drift", f"{rec(dr):.1%}", delta=f"{(rec(dr) - rec(cl)):.1%}" if len(cl) else None)
    a, b = st.columns(2)
    min_gain = a.number_input("Minimum F1 gain to promote", 0.0, 0.2, 0.01, 0.005)
    max_reg = b.number_input("Maximum allowed clean-data regression", 0.0, 0.05, 0.005, 0.001, format="%.3f")
    if st.button("Run analyst feedback and retraining", type="primary"):
        with st.spinner("Simulating analyst review, training challenger..."):
            s.feedback = run_feedback(sys, h, min_gain, max_reg)
    fb = s.feedback
    if fb:
        st.subheader("Simulated analyst feedback")
        st.dataframe(fb["review"].style.format({"Value": "{:.3f}"}), hide_index=True)
        st.subheader("Challenger vs production")
        st.caption(f"Challenger trained on the original data plus {fb['n_fb']} analyst-labelled recent records (analyst error 5%).")
        st.dataframe(fb["table"].style.format("{:.3f}"))
        for r in fb["reasons"]:
            (st.success if r.startswith("PASS") else st.error)(r)
        if fb["promote"]:
            st.success("All guardrails passed: the challenger can be promoted.")
            if st.button("Promote challenger to production"):
                ver = f"v1.{len(s.registry)}"
                for r in s.registry:
                    if r["status"] == "production":
                        r["status"] = "retired"
                s.registry.append(dict(version=ver, model=sys["prod_name"] + " (retrained)",
                                       created=datetime.now().isoformat(timespec="seconds"),
                                       status="production", note=f"promoted, F1 gain {fb['gain']:+.3f}"))
                sys["prod_model"] = fb["challenger"]; sys["version"] = ver
                s.feedback = None
                reset_stream()
                st.rerun()
        else:
            st.warning("Challenger rejected by the guardrails: production model kept. "
                       "(Try different thresholds, or run more drifted ticks so more recent labelled data exists.)")
    st.subheader("Model registry")
    st.dataframe(pd.DataFrame(s.registry), hide_index=True)


def page_export(sys):
    s = st.session_state
    st.header("Export")
    bundle = dict(version=sys["version"], production_model_name=sys["prod_name"], production_model=sys["prod_model"],
                  all_models=sys["models"], multiclass_model=sys["mc_model"], autoencoder=sys["ae"],
                  autoencoder_threshold=sys["ae_thr"], scaler=sys["scaler"], selected_features=sys["selected"],
                  all_features=ALL_FEATURES, classes=CLASSES, severity_map=CAT_SEVERITY, registry=s.registry)
    buf = pickle.dumps(bundle)
    st.download_button("⬇ Download trained models (nipa_models.pkl)", buf, "nipa_models.pkl")
    st.code("""import pickle, pandas as pd
b = pickle.load(open("nipa_models.pkl", "rb"))
# df = DataFrame with the raw columns used in this demo; build features exactly as nipa_simulation.build_features(df)
# X = b["scaler"].transform(features[b["selected_features"]])
# prob = b["production_model"].predict_proba(X)[:, 1]""", language="python")
    h = s.hist
    if h.empty:
        st.info("Run the live simulation to export alerts, incidents and results.")
    else:
        alerts = h[h.pred == "Intrusion"]
        inc = build_incidents(alerts)
        c = st.columns(4)
        c[0].download_button("alerts.csv", alerts.to_csv(index=False), "security_alerts.csv")
        c[1].download_button("incidents.csv", inc.to_csv(index=False) if len(inc) else "", "incident_tickets.csv")
        c[2].download_button("all_results.csv", h.to_csv(index=False), "detection_results.csv")
        c[3].download_button("registry.json", json.dumps(s.registry, indent=2), "model_registry.json")
    if st.button("Also save everything to ./nipa_outputs/ on the machine running Streamlit"):
        os.makedirs("nipa_outputs", exist_ok=True)
        open("nipa_outputs/nipa_models.pkl", "wb").write(buf)
        json.dump(s.registry, open("nipa_outputs/model_registry.json", "w"), indent=2)
        if not h.empty:
            h.to_csv("nipa_outputs/detection_results.csv", index=False)
            h[h.pred == "Intrusion"].to_csv("nipa_outputs/security_alerts.csv", index=False)
            build_incidents(h[h.pred == "Intrusion"]).to_csv("nipa_outputs/incident_tickets.csv", index=False)
        st.success("Saved to ./nipa_outputs/")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    init_state()
    s = st.session_state
    st.sidebar.title("🛡️ NIPA")
    n = st.sidebar.slider("Training records", 2000, 8000, 4000, 500)
    seed = st.sidebar.number_input("Random seed", 0, 9999, 42)
    if "sys" not in s:
        load_system(n, int(seed))
    if st.sidebar.button("Rebuild / retrain system"):
        build_system.clear()
        load_system(n, int(seed))
        st.rerun()
    pages = {"Overview": page_overview, "Data & EDA": page_data, "Models & Hybrid Engine": page_models,
             "Live SOC Simulation": page_live, "Feedback & Retraining": page_feedback, "Export": page_export}
    page = st.sidebar.radio("Navigate", list(pages), key="page")
    if page != "Live SOC Simulation" and s.running:
        s.running = False          # pause the stream when leaving the live page
    pages[page](s.sys)


main()
