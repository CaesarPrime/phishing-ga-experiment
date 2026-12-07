"""
Phishing URL detection with Genetic Algorithm feature selection
----------------------------------------------------------------
Produces EVERY number needed for the journal article
(Tables 2-6 and Figures 2-3), from a REAL labelled URL dataset.

USAGE (Windows / Linux / macOS):
    pip install pandas numpy scikit-learn matplotlib joblib
    python run_phishing_ga_experiment.py  path/to/dataset.csv

The CSV needs one column with the URL and one with the label.
Column names are detected automatically, e.g. the Kaggle datasets:
  - "Phishing Site URLs"          (columns: URL, Label  -> good / bad)
  - "Web page phishing detection" (columns: url, status -> legitimate / phishing)
  - "Malicious URLs dataset"      (columns: url, type   -> benign / phishing ...)
  - PhiUSIIL (UCI)                (columns: URL, label  -> 1 legitimate / 0 phishing)

Outputs (in folder ./results):
  results_for_article.txt  - all tables, ready to copy into the manuscript
  results.json             - same numbers in machine-readable form
  figure2_ga_fitness.png   - GA fitness per generation (black and white)
  figure3_confusion.png    - confusion matrix of the GA model (black and white)
"""
import sys, os, re, json, time, io
from urllib.parse import urlparse
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

SEED = 42
N_PER_CLASS = 5000          # 5,000 legitimate + 5,000 phishing = 10,000 records
POP_SIZE, GENERATIONS = 20, 20
CROSSOVER_RATE, MUTATION_RATE, ELITE, TOURNAMENT_K = 0.8, 0.05, 2, 3
SIZE_PENALTY = 0.005        # small penalty that favours smaller feature subsets

SUSPICIOUS = ["login", "signin", "verify", "update", "account", "secure", "bank",
              "confirm", "password", "webscr", "ebayisapi", "free", "lucky", "bonus"]
FEATURES = ["url_length", "hostname_length", "path_length", "query_length",
            "num_dots", "num_hyphens", "num_underscores", "num_slashes",
            "num_question_marks", "num_equals", "num_at", "num_ampersand",
            "num_percent", "num_digits", "num_letters", "num_subdomains",
            "has_ip_address", "uses_https", "has_suspicious_keyword", "digit_ratio"]
IP_RE = re.compile(r"(\d{1,3}\.){3}\d{1,3}")


def extract(url: str) -> list:
    url = str(url).strip()
    p = urlparse(url if "://" in url else "http://" + url)
    host = p.hostname or ""
    digits = sum(c.isdigit() for c in url)
    return [len(url), len(host), len(p.path), len(p.query),
            url.count("."), url.count("-"), url.count("_"), url.count("/"),
            url.count("?"), url.count("="), url.count("@"), url.count("&"),
            url.count("%"), digits, sum(c.isalpha() for c in url),
            max(host.count(".") - 1, 0),
            int(bool(IP_RE.search(host))), int(url.lower().startswith("https")),
            int(any(k in url.lower() for k in SUSPICIOUS)),
            round(digits / max(len(url), 1), 4)]


def load(path):
    df = pd.read_csv(path, low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    ucol = next((cols[c] for c in ["url", "urls", "domain"] if c in cols), None)
    lcol = next((cols[c] for c in ["label", "status", "type", "class", "result", "target"] if c in cols), None)
    if not ucol or not lcol:
        sys.exit(f"Could not find URL/label columns in {list(df.columns)}")
    lab = df[lcol].astype(str).str.strip().str.lower()
    phish = {"bad", "phishing", "malicious", "phish", "-1"}
    legit = {"good", "legitimate", "benign", "legit", "safe"}
    if "phiusiil" in os.path.basename(path).lower() or set(lab.unique()) <= {"0", "1"}:
        # PhiUSIIL convention: 1 = legitimate, 0 = phishing
        y = lab.map({"0": 1, "1": 0})
    else:
        y = lab.map(lambda v: 1 if v in phish else (0 if v in legit else np.nan))
    out = pd.DataFrame({"url": df[ucol], "y": y}).dropna().drop_duplicates("url")
    out["y"] = out["y"].astype(int)
    return out, ucol, lcol, len(df)


def fitness(mask, X, y):
    if mask.sum() == 0:
        return 0.0, 0.0
    rf = RandomForestClassifier(n_estimators=50, random_state=SEED, n_jobs=-1)
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    acc = cross_val_score(rf, X[:, mask.astype(bool)], y, cv=cv, scoring="accuracy").mean()
    return acc - SIZE_PENALTY * mask.sum() / len(mask), acc


def genetic_algorithm(X, y):
    rng = np.random.default_rng(SEED)
    n = X.shape[1]
    pop = rng.integers(0, 2, (POP_SIZE, n))
    pop[0] = 1                                   # include the full feature set
    history, cache = [], {}

    def evaluate(ind):
        k = ind.tobytes()
        if k not in cache:
            cache[k] = fitness(ind, X, y)
        return cache[k]

    for g in range(GENERATIONS + 1):
        scores = np.array([evaluate(i) for i in pop])
        fit, acc = scores[:, 0], scores[:, 1]
        b = int(fit.argmax())
        history.append({"generation": g, "best_fitness": round(float(fit[b]), 4),
                        "best_cv_accuracy": round(float(acc[b]), 4),
                        "mean_fitness": round(float(fit.mean()), 4),
                        "num_features": int(pop[b].sum())})
        print(f"Gen {g:2d}  best fitness={fit[b]:.4f}  cv acc={acc[b]:.4f}  features={pop[b].sum()}")
        if g == GENERATIONS:
            return pop[b], history
        new = [pop[i].copy() for i in fit.argsort()[::-1][:ELITE]]
        while len(new) < POP_SIZE:
            p1, p2 = (pop[max(rng.choice(POP_SIZE, TOURNAMENT_K, replace=False), key=lambda i: fit[i])]
                      for _ in range(2))
            c1, c2 = p1.copy(), p2.copy()
            if rng.random() < CROSSOVER_RATE:
                m = rng.random(n) < 0.5
                c1[m], c2[m] = p2[m], p1[m]
            for c in (c1, c2):
                flip = rng.random(n) < MUTATION_RATE
                c[flip] = 1 - c[flip]
                new.append(c)
        pop = np.array(new[:POP_SIZE])


def evaluate_model(cols, Xtr, Xte, ytr, yte):
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    t = time.time(); rf.fit(Xtr[:, cols], ytr); train_t = time.time() - t
    t = time.time(); pred = rf.predict(Xte[:, cols]); pred_t = (time.time() - t) / len(yte) * 1000
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    buf = io.BytesIO(); joblib.dump(rf, buf)
    return rf, {"accuracy": accuracy_score(yte, pred) * 100,
                "precision": precision_score(yte, pred) * 100,
                "recall": recall_score(yte, pred) * 100,
                "f1": f1_score(yte, pred) * 100,
                "fpr": fp / (fp + tn) * 100,
                "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
                "train_seconds": round(train_t, 3), "ms_per_url": round(pred_t, 4),
                "model_kb": round(len(buf.getvalue()) / 1024, 1)}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    os.makedirs("results", exist_ok=True)
    data, ucol, lcol, raw_rows = load(sys.argv[1])
    n = min(N_PER_CLASS, data.y.value_counts().min())
    data = pd.concat([data[data.y == c].sample(n, random_state=SEED) for c in (0, 1)])
    X = np.array([extract(u) for u in data.url], dtype=float)
    y = data.y.values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    print("\nRunning Genetic Algorithm feature selection ...")
    t = time.time(); best, hist = genetic_algorithm(Xtr, ytr); ga_time = time.time() - t
    sel = np.where(best == 1)[0]; all_cols = np.arange(X.shape[1])

    _, base = evaluate_model(all_cols, Xtr, Xte, ytr, yte)
    rf_ga, ga = evaluate_model(sel, Xtr, Xte, ytr, yte)

    # 5-fold cross-validation on the full balanced set (robustness check)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    cv_base = cross_val_score(rf, X, y, cv=cv) * 100
    cv_ga = cross_val_score(rf, X[:, sel], y, cv=cv) * 100

    imp = sorted(zip([FEATURES[i] for i in sel], rf_ga.feature_importances_), key=lambda z: -z[1])

    R = {"dataset_file": os.path.basename(sys.argv[1]), "raw_rows": raw_rows,
         "url_column": ucol, "label_column": lcol, "records_used": int(len(y)),
         "per_class": int(n), "train": int(len(ytr)), "test": int(len(yte)),
         "initial_features": len(FEATURES), "selected_features": [FEATURES[i] for i in sel],
         "removed_features": [f for i, f in enumerate(FEATURES) if i not in sel],
         "ga_seconds": round(ga_time, 2), "ga_history": hist,
         "baseline_all_features": base, "proposed_ga_model": ga,
         "cv5_baseline_mean_sd": [round(cv_base.mean(), 2), round(cv_base.std(), 2)],
         "cv5_ga_mean_sd": [round(cv_ga.mean(), 2), round(cv_ga.std(), 2)],
         "feature_importance": [[f, round(float(v), 4)] for f, v in imp]}
    json.dump(R, open("results/results.json", "w"), indent=2)

    L = []
    L.append(f"DATASET: {R['dataset_file']}  ({raw_rows} raw rows; URL column '{ucol}', label column '{lcol}')")
    L.append(f"Balanced sample used: {len(y)} URLs ({n} legitimate + {n} phishing); train {len(ytr)} / test {len(yte)}\n")
    L.append("TABLE 2 - Genetic Algorithm progress (best individual per generation)")
    L.append("Generation | No. of features | CV accuracy | Fitness")
    for h in hist:
        if h["generation"] in (0, 1, 2, 3, 5, 10, 15, GENERATIONS):
            L.append(f"{h['generation']:>10} | {h['num_features']:>15} | {h['best_cv_accuracy']:.4f}      | {h['best_fitness']:.4f}")
    L.append(f"\nSelected features ({len(sel)}): {', '.join(R['selected_features'])}")
    L.append(f"Removed features ({len(R['removed_features'])}): {', '.join(R['removed_features'])}")
    L.append(f"GA run time: {ga_time:.1f} s\n")
    L.append("TABLE 3 - Confusion matrix of the proposed GA model (test set)")
    L.append(f"Actual phishing:   predicted phishing {ga['TP']}, predicted legitimate {ga['FN']}")
    L.append(f"Actual legitimate: predicted phishing {ga['FP']}, predicted legitimate {ga['TN']}\n")
    L.append("TABLE 4 - Baseline (all 20 features) vs proposed GA model (same test set)")
    L.append("Metric               | Baseline RF (20) | GA-RF (%d)" % len(sel))
    for k, name in [("accuracy", "Accuracy (%)"), ("precision", "Precision (%)"), ("recall", "Recall (%)"),
                    ("f1", "F1-score (%)"), ("fpr", "False-positive rate (%)"),
                    ("train_seconds", "Training time (s)"), ("ms_per_url", "Prediction time (ms/URL)"),
                    ("model_kb", "Model size (KB)")]:
        L.append(f"{name:<20} | {base[k]:>16.2f} | {ga[k]:.2f}")
    L.append(f"Baseline confusion: TP {base['TP']}, FN {base['FN']}, FP {base['FP']}, TN {base['TN']}\n")
    L.append("TABLE 5 - 5-fold cross-validation accuracy (mean +/- SD)")
    L.append(f"Baseline RF: {cv_base.mean():.2f} +/- {cv_base.std():.2f}")
    L.append(f"GA-RF:       {cv_ga.mean():.2f} +/- {cv_ga.std():.2f}\n")
    L.append("TABLE 6 - Feature importance of the GA-selected features")
    for f, v in imp:
        L.append(f"{f:<24} {v:.4f}")
    txt = "\n".join(L)
    open("results/results_for_article.txt", "w").write(txt)
    print("\n" + txt)

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        g = [h["generation"] for h in hist]
        plt.figure(figsize=(6, 4))
        plt.plot(g, [h["best_fitness"] for h in hist], "k-o", ms=4, label="Best fitness")
        plt.plot(g, [h["mean_fitness"] for h in hist], "k--", label="Mean fitness")
        plt.xlabel("Generation"); plt.ylabel("Fitness"); plt.legend(); plt.grid(alpha=.3, color="grey")
        plt.tight_layout(); plt.savefig("results/figure2_ga_fitness.png", dpi=300); plt.close()
        cm = np.array([[ga["TP"], ga["FN"]], [ga["FP"], ga["TN"]]])
        plt.figure(figsize=(4.5, 4)); plt.imshow(cm, cmap="Greys")
        for i in range(2):
            for j in range(2):
                plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
        plt.xticks([0, 1], ["Phishing", "Legitimate"]); plt.yticks([0, 1], ["Phishing", "Legitimate"])
        plt.xlabel("Predicted class"); plt.ylabel("Actual class")
        plt.tight_layout(); plt.savefig("results/figure3_confusion.png", dpi=300); plt.close()
    except ImportError:
        print("matplotlib not installed - figures skipped")
    print("\nDone. Copy the numbers from results/results_for_article.txt into the yellow cells of the manuscript.")


if __name__ == "__main__":
    main()
