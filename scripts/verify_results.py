"""Independent, standard-library audit of historical FULL results.

No GPU, model weights, dataset downloads, or network needed.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "full"
CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
           "Industrial", "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
EXPECTED = {"CNN", "Demo", "ResNet50", "EfficientNet", "ViT", "YOLOcls",
            "TorchGeo18", "GeoAI18", "Spectre_RGB", "Spectre_NIR", "Spectre_NDVI",
            "Spectre_ALL", "Split_aleatoire", "Split_spatial", "RF_RGB", "RF_13", "RF_13_indices"}

def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def near(a, b, atol=1e-8):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=atol)

def metrics(truth, pred, classes):
    """Recompute macro precision, recall and F1; undefined scores are zero."""
    cm = Counter(zip(truth, pred))
    per = {}
    for label in classes:
        tp = cm[label, label]
        n_true = sum(cm[label, x] for x in classes)
        n_pred = sum(cm[x, label] for x in classes)
        p = tp / n_pred if n_pred else 0
        r = tp / n_true if n_true else 0
        f = 2*p*r/(p+r) if p+r else 0
        per[label] = {"precision": p, "recall": r, "f1-score": f, "support": n_true}
    return {
        "accuracy": sum(cm[x, x] for x in classes)/len(truth),
        "precision": sum(p["precision"] for p in per.values())/len(classes),
        "recall": sum(p["recall"] for p in per.values())/len(classes),
        "f1": sum(p["f1-score"] for p in per.values())/len(classes),
    }, per

def verify(root=RESULTS):
    root = Path(root)
    manifest = rows(root/"partitions.csv")
    by_id = {r["id"]: r for r in manifest}
    require(len(manifest)==len(by_id)==27000, "Partition IDs must be unique: 27,000")
    require(set(r["classe"] for r in manifest)==set(CLASSES), "Unexpected labels")
    require(all(CLASSES[int(r["y"])]==r["classe"] for r in manifest), "Class index mismatch")
    expected_counts = {"train": 16200, "val": 5400, "test": 5400}
    for column in ("split","spatial","aleatoire"):
        require(Counter(r[column] for r in manifest)==expected_counts, f"Split count mismatch: {column}")
    require(Counter((r["classe"], r["spatial"]) for r in manifest)==
            Counter((r["classe"], r["aleatoire"]) for r in manifest), "Spatial/random class count mismatch")
    score_files = {p.name[:-11]: p for p in root.glob("*_score.json")}
    require(set(score_files)==EXPECTED, "Unexpected or missing experiment scores")
    summary = {r["name"]:r for r in rows(root/"Bilan.csv")}
    require(set(summary)==EXPECTED, "Summary experiments mismatch")
    audit = []
    for name, path in sorted(score_files.items()):
        score = read_json(path)
        pred = rows(root/f"{name}_predictions.csv")
        labels = score.get("classes", CLASSES)
        require(set(labels)<=set(CLASSES), f"{name}: invalid class")
        ids = [p["id"] for p in pred]
        require(len(ids)==len(set(ids))==(135 if name=="Demo" else 5400), f"{name}: duplicate/missing predictions")
        split = "spatial" if name=="Split_spatial" else ("aleatoire" if name=="Split_aleatoire" else "split")
        all_test = {r["id"] for r in manifest if r[split]=="test"}
        require(set(ids)<=all_test, f"{name}: prediction outside test")
        if name!="Demo":
            require(set(ids)==all_test, f"{name}: incomplete test")
        else:
            require(Counter(p["vrai"] for p in pred)=={"Forest":45,"Residential":45,"SeaLake":45}, "Demo class count")
        ties = 0
        for p in pred:
            require(p["vrai"]==by_id[p["id"]]["classe"], f"{name}: wrong ground-truth label")
            require(p["predit"] in labels and p["vrai"] in labels, f"{name}: unknown label")
            probs = {c:float(p[c]) for c in labels}
            require(all(math.isfinite(x) and 0<=x<=1 for x in probs.values()), f"{name}: invalid probability")
            require(near(sum(probs.values()),1,1e-5), f"{name}: probabilities do not sum to 1")
            require(near(probs[p["predit"]],max(probs.values()),1e-7), f"{name}: prediction not a maximum")
            if p["predit"]!=max(probs,key=probs.get):
                ties += 1
        recomputed, per = metrics([p["vrai"] for p in pred],[p["predit"] for p in pred],labels)
        for k,value in recomputed.items():
            require(near(value,score[k]), f"{name}: {k} disagrees with scores")
            require(near(value,summary[name][k]), f"{name}: {k} disagrees with Bilan")
        cls = {next(iter(r.values())):r for r in rows(root/f"{name}_classes.csv")}
        for label, values in per.items():
            for k,v in values.items():
                require(near(v,cls[label][k]), f"{name}: {label} {k} discrepancy")
        if score.get("epoch") is not None:
            history = rows(root/f"{name}_courbes.csv")
            best = max(history,key=lambda r:float(r["val_f1"]))
            require(int(best["epoch"])==score["epoch"] and near(best["val_f1"],score["val_f1"]), f"{name}: checkpoint selection mismatch")
        audit.append({"name":name,"n_test":len(pred),**recomputed,"argmax_ties_after_csv":ties})
    require((root/"TorchGeo18_predictions.csv").read_bytes()==(root/"GeoAI18_predictions.csv").read_bytes(),
            "Archived readers do not have identical predictions")
    tiles = rows(root/"Maroc_tuiles.csv")
    xy = {(int(r["ligne"]),int(r["colonne"])) for r in tiles}
    require(len(tiles)==len(xy)==247 and all(0<=i<16 and 0<=j<16 for i,j in xy),"Invalid map grid")
    agreement = sum(r["Sentinel"]==r["Landsat"] for r in tiles)
    for r in tiles:
        for sensor in ("Sentinel","Landsat"):
            require(r[sensor] in CLASSES and 0<=float(r[sensor+"_score"])<=1, "Invalid map prediction")
    original = read_json(root/"Maroc_accord.json")
    require(original["tuiles"]==len(tiles) and near(original["accord"],agreement/len(tiles)),"Map agreement discrepancy")
    best_val = max((read_json(score_files[n]) for n in ("CNN","ResNet50","EfficientNet","ViT","YOLOcls")),key=lambda s:s["val_f1"])
    require(best_val["name"]==original["modele"],"Map checkpoint selection discrepancy")
    return {"tiles":len(manifest),"split_counts":expected_counts,"experiments":len(audit),
            "prediction_rows":sum(a["n_test"] for a in audit),"metrics":audit,
            "reader_predictions_byte_identical":True,"casablanca":{"model":original["modele"],
            "matched":agreement,"valid_tiles":len(tiles),"agreement":agreement/len(tiles)}}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--output", type=Path, help="Optional machine-readable audit JSON")
    args=ap.parse_args()
    report=verify(args.results)
    for a in report["metrics"]:
        print(f'{a["name"]:18s} n={a["n_test"]:4d} accuracy={a["accuracy"]:.4f} macro-F1={a["f1"]:.4f}')
    print(f'PASS: {report["experiments"]} experiments, {report["prediction_rows"]:,} predictions; '
          f'Casablanca agreement {report["casablanca"]["matched"]}/{report["casablanca"]["valid_tiles"]}.')
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    main()
