"""Merlin: external evaluation on LiMT (arterial phase only; HH / primary liver cancer / metastasis, cases with one tumor type).
LP: Merlin image features (2048-d), StandardScaler + L2 LogisticRegressionCV (as linear_probe.py), fitted on all
517 MCT-LTDiag cases (five classes, arterial phase only), applied unchanged. PLC = P(HCC)+P(ICC), met = P(BCLM)+P(CRLM).
Zero-shot: Merlin phecode probabilities; PLC = max(155.1, 155), met = 198.4 (no phecode for HH; PLC vs met in malignant tumors only).
"""
import warnings; warnings.filterwarnings("ignore")
import os
MCT_LABELS = os.environ.get("MCT_LABELS", "mctlt/labels_all.csv")
LIMT_DIR = os.environ.get("LIMT_DIR", "limt")  # data/cls_labels.csv, results_radar_feat/, results_merlin/
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
C3 = ["PLC", "met", "HH"]
def feats(path):
    d = torch.load(path, weights_only=False)
    return pd.DataFrame({k.replace(".nii.gz", "").replace(".nii", ""): np.asarray(v["肝"]["query"]).ravel() for k, v in d.items() if "肝" in v}).T
def mfeat(p):
    z = np.load(p); return pd.DataFrame(z["emb2048"], index=[str(i).replace(".nii", "") for i in z["ids"]])
# LiMT labels
l = pd.read_csv(os.path.join(LIMT_DIR, "data", "cls_labels.csv")); l.columns = ["f", "normal", "cyst", "HH", "met", "PLC"]
l["id"] = l.f.str.replace(".nii", "", regex=False)
tum = l[["HH", "met", "PLC"]]; l = l[tum.sum(1) == 1]; l["y"] = tum.loc[l.index].idxmax(1)
l = l.set_index("id")
# MCT training
lab = pd.read_csv(MCT_LABELS, header=None, names=["id", "t"]).set_index("id")["t"]
Ftr = mfeat(os.path.join(os.environ.get("MERLIN_DIR", "results_merlin"), "merlin_art.npz")); ids = sorted(set(Ftr.index) & set(lab.index))
m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 11), cv=5, max_iter=3000, scoring="balanced_accuracy", n_jobs=-1))
m.fit(Ftr.loc[ids].values, lab.loc[ids].values); cls = list(m.classes_)
Fte = mfeat(os.path.join(LIMT_DIR, "results_merlin", "merlin_art.npz")); te = [i for i in l.index if i in Fte.index]
P = pd.DataFrame(m.predict_proba(Fte.loc[te].values), index=te, columns=cls)
S = pd.DataFrame({"PLC": P.HCC + P.ICC, "met": P.BCLM + P.CRLM, "HH": P.HH})
y = l.loc[te, "y"].values
def report(name, pred):
    rng = np.random.default_rng(0); b = [accuracy_score(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    mal = y != "HH"
    print(f"\n[{name}] n={len(y)} acc {accuracy_score(y, pred):.3f} (95% CI {np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}) "
          f"kappa {cohen_kappa_score(y, pred):.2f}; malignant predicted as HH {int((pred[mal] == 'HH').sum())}/{int(mal.sum())}")
    print(pd.DataFrame(confusion_matrix(y, pred, labels=C3), index=C3, columns=C3).to_string())
report("Merlin linear probe (MCT art -> LiMT)", S.idxmax(1).values)
print("LP 5-class argmax distribution by true type:\n", pd.crosstab(y, P.idxmax(1).values).to_string())
zz = np.load(os.path.join(LIMT_DIR, "results_merlin", "merlin_art.npz")); ph = pd.read_csv(os.environ.get("MERLIN_PHENOTYPES", "phenotypes.csv"), dtype={"phecode": str})
pr = pd.DataFrame(zz["pheno_prob"], index=[str(i).replace(".nii", "") for i in zz["ids"]]).loc[te]
col = lambda c: pr[ph.index[ph.phecode == c][0]]
Z = pd.DataFrame({"PLC": np.maximum(col("155.1"), col("155")), "met": col("198.4"), "HH": 0.0})
mal = y != "HH"; pz = Z[["PLC", "met"]].idxmax(1).values
print(f"\n[zero-shot Merlin art, PLC vs met, malignant only] n={mal.sum()} acc {accuracy_score(y[mal], pz[mal]):.3f}")
print(pd.crosstab(y[mal], pz[mal]).to_string())
yy = y.copy(); Sm = S.copy()
y = y[mal]; report("Merlin LP transferred, PLC vs met (malignant only, 2-class argmax)", Sm[["PLC", "met"]].idxmax(1).values[mal]); y = yy
from sklearn.metrics import roc_auc_score
print("\n[binary, AUC]")
for nm, sc in [("LP", S)]:
    mal = (y != "HH"); print(f"{nm}: malignant vs HH AUC {roc_auc_score(mal, 1 - sc.HH / sc.sum(1)):.3f}", end="; ")
    k = np.isin(y, ["PLC", "HH"]); print(f"PLC vs HH AUC {roc_auc_score(y[k] == 'PLC', (sc.PLC / (sc.PLC + sc.HH)).values[k]):.3f}", end="; ")
    k = np.isin(y, ["PLC", "met"]); print(f"PLC vs met AUC {roc_auc_score(y[k] == 'PLC', (sc.PLC / (sc.PLC + sc.met)).values[k]):.3f}")

# --- within-LiMT CV (stratified 5-fold x 20): (1) recalibration of the MCT model's outputs, (2) LP from scratch
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
PROBS = []
def cv_pred(X, fit):
    Pm = np.zeros((len(y), 3)); n = np.zeros(len(y))
    for tr, te_ in RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0).split(X, y):
        mm = fit().fit(X[tr], y[tr]); Pm[te_] += pd.DataFrame(mm.predict_proba(X[te_]), columns=mm.classes_)[C3].values; n[te_] += 1
    Pm = Pm / n[:, None]; PROBS.append(Pm); return np.array(C3)[Pm.argmax(1)]
L = np.log(S[C3].values + 1e-6)
report("recalibrated MCT model (LiMT CV, 3 params x 3 on log-probs)", cv_pred(L, lambda: LogisticRegression(C=1.0, max_iter=2000)))
report("LP trained within LiMT (CV)", cv_pred(Fte.loc[te].values, lambda: make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 11), cv=5, max_iter=3000, scoring="balanced_accuracy"))))
out = pd.DataFrame({"y": y, "transferred": S[C3].idxmax(1).values,
                    "recalibrated": cv_pred(L, lambda: LogisticRegression(C=1.0, max_iter=2000))}, index=te)
out.to_csv(os.path.join(LIMT_DIR, "limt_eval_merlin_preds.csv"))

Prc = PROBS[-1]  # recalibrated (last cv_pred call above)
print(f"\n[recalibrated] AUC malignant vs HH {roc_auc_score(y != 'HH', 1 - Prc[:, C3.index('HH')]):.3f}")
