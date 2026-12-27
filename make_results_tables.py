"""Collect the results of all trained DFU models into the summary tables.
Run from DFUD PROJECT after training and after testset_results/predict_torch.py, with the base anaconda python (needs openpyxl):
    PYTHONNOUSERSITE=1 /home/kleitsicserver2/anaconda3/bin/python make_results_tables.py
Writes dfu_results_summary.csv, testset_results/predictions_p_ulcer.csv, testset_results/summary.csv, dfu_results_all_models.xlsx.
"""
import json, csv, glob
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

# ---- internal test ------------------------------------------------------------------------------------------------
res = [json.load(open(f)) for f in glob.glob("dfu_*_results/test_metrics.json")]
assert len(res) == 22
cm0 = res[0]["confusion_matrix"]; n_ulcer, n_no = sum(cm0[0]), sum(cm0[1])
assert all((sum(r["confusion_matrix"][0]), sum(r["confusion_matrix"][1])) == (n_ulcer, n_no) for r in res)
n_whole = sum(v[1] for k, v in next(r for r in res if "per_source_test" in r)["per_source_test"].items() if "patch" not in k)
h = ["Model", "Accuracy", "Sensitivity (ulcer)", "Specificity (ulcer)", "F1 macro", "ROC-AUC", "MCC", "Missed ulcers", "False alarms",
     f"Whole-photo test images correct (of {n_whole})"]
rows = []
for r in res:
    t, cm, ps = r["test"], r["confusion_matrix"], r.get("per_source_test")
    rows.append([r["display"]] + [round(t[k], 4) for k in ["Accuracy", "Sensitivity (ulcer)", "Specificity (ulcer)", "F1-score (macro)",
                                                           "ROC-AUC (OvR macro)", "MCC"]]
                + [cm[0][1], cm[1][0], sum(v[0] for k, v in ps.items() if "patch" not in k) if ps else ""])
rows.sort(key=lambda r: (-r[6], r[0]))
fh = open("dfu_results_summary.csv", "w", newline=""); w = csv.writer(fh); w.writerow(h); w.writerows(rows); fh.close()
print(f"internal test: {n_ulcer} ulcer, {n_no} no ulcer, {n_whole} whole-foot photographs")
for r in rows: print(f"{r[0][:40]:<41} acc {r[1]:.3f} auc {r[5]:.4f} mcc {r[6]:.3f} miss {r[7]} fa {r[8]} whole {r[9]}")

# ---- external photographs (DFU/TestSet) ------------------------------------------------------------------------------
L = list(csv.DictReader(open("testset_results/provisional_labels.csv")))
P = json.load(open("testset_results/p_ulcer_torch.json")); names = list(P); assert len(names) == 22
fh = open("testset_results/predictions_p_ulcer.csv", "w", newline=""); w = csv.writer(fh); w.writerow(["number", "file", "provisional_label"] + names)
for i, r in enumerate(L): w.writerow([i, r["file"], r["label"]] + [round(P[n][i], 4) for n in names])
fh.close()
idx = {k: [i for i, r in enumerate(L) if r["label"] == k] for k in ["ulcer", "lesion_no_open_wound", "healthy"]}
old = {r["model"]: r for r in csv.DictReader(open("v1_patches_only/testset_results/summary.csv"))}
S = []
for n in names:
    pos = lambda k: sum(P[n][i] >= 0.5 for i in idx[k]); o = old.get(n, {})
    S.append([n, pos("ulcer"), o.get("ulcers_detected", ""), pos("lesion_no_open_wound"), o.get("non_open_lesions_called_ulcer", ""),
              pos("healthy"), o.get("healthy_called_ulcer", "")])
S.sort(key=lambda r: (r[3] + r[5] + (134 - r[1]), r[0]))
fh = open("testset_results/summary.csv", "w", newline=""); w = csv.writer(fh)
w.writerow(["model", "ulcers_detected_of_134", "round1", "non_open_lesions_called_ulcer_of_16", "round1", "healthy_called_ulcer_of_2", "round1"])
w.writerows(S); fh.close()
print("external photographs")
for r in S: print(f"{r[0][:40]:<41} ulcers {r[1]} (was {r[2]})  lesions->ulcer {r[3]} (was {r[4]})  healthy->ulcer {r[5]} (was {r[6]})")

# ---- Excel ---------------------------------------------------------------------------------------------------------
a = pd.read_csv("dfu_results_summary.csv"); b = pd.read_csv("testset_results/summary.csv")
b.columns = ["Model", "t_ulc", "t_ulc_r1", "t_les", "t_les_r1", "t_h", "t_h_r1"]
d = a.merge(b, on="Model", how="left"); assert len(d) == 22 and d.t_ulc.notna().all()
wb = Workbook(); ws = wb.active; ws.title = "Results"; F = "Arial"
ws["A1"] = "DFU ulcer detection: results for all 22 models (after retraining with whole-foot photos, warts and healthy feet)"
ws["A1"].font = Font(name=F, bold=True, size=12)
ws["A2"] = (f"Internal test: {n_ulcer + n_no} held-out images ({n_ulcer} ulcer, {n_no} no ulcer). TestSet: 168 photos, provisionally labelled by eye, "
            "not by a clinician (134 ulcer, 16 non-open lesions, 2 healthy, 16 unsure and left out).")
ws["A2"].font = Font(name=F, italic=True, size=9)
hdr = ["Model", "Internal accuracy", "Sensitivity (ulcer)", "Specificity (ulcer)", "F1 macro", "ROC-AUC", "MCC", f"Missed ulcers (of {n_ulcer})",
       f"False alarms (of {n_no})", "TestSet ulcers found (of 134)", "TestSet non-open lesions called ulcer (of 16)",
       "TestSet healthy feet called ulcer (of 2)", "Before retraining: TestSet ulcers found (of 134)",
       "Before retraining: non-open lesions called ulcer (of 16)", "Before retraining: healthy feet called ulcer (of 2)"]
thin = Side(style="thin", color="BBBBBB"); bd = Border(left=thin, right=thin, top=thin, bottom=thin)
for j, t in enumerate(hdr, 1):
    c = ws.cell(4, j, t); c.font = Font(name=F, bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="305496")
    c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center"); c.border = bd
cols = ["Model", "Accuracy", "Sensitivity (ulcer)", "Specificity (ulcer)", "F1 macro", "ROC-AUC", "MCC", "Missed ulcers", "False alarms",
        "t_ulc", "t_les", "t_h", "t_ulc_r1", "t_les_r1", "t_h_r1"]
fmt = {2: "0.0%", 3: "0.0%", 4: "0.0%", 5: "0.0000", 6: "0.0000", 7: "0.0000"}
for i, r in enumerate(d[cols].itertuples(index=False), 5):
    for j, v in enumerate(r, 1):
        if j > 1: v = float(v) if j <= 7 else int(v)
        c = ws.cell(i, j, v); c.font = Font(name=F, bold=(r[0] == "ConvNeXt-T")); c.border = bd
        if j > 1: c.alignment = Alignment(horizontal="center")
        if j in fmt: c.number_format = fmt[j]
        if r[0] == "ConvNeXt-T": c.fill = PatternFill("solid", fgColor="E2EFDA")
ws.row_dimensions[4].height = 62; ws.column_dimensions["A"].width = 48
for j in range(2, 16): ws.column_dimensions[ws.cell(4, j).column_letter].width = 15
ws.freeze_panes = "B5"; ws.auto_filter.ref = f"A4:O{4 + len(d)}"
n = 5 + len(d) + 1
notes = ["Notes",
         "ConvNeXt-T (highlighted) is the model used in the web app.",
         "Decision threshold is 0.5 for every model; it was not tuned.",
         "Internal test scores are optimistic: training patches were cropped from the same original photos and there are no patient IDs.",
         "TestSet labels are provisional (testset_results/provisional_labels.csv) and the non-ulcer group is small (18 photos).",
         "'Before retraining' = models trained on patches only (results kept in v1_patches_only/).",
         "17 unsuitable healthy-foot photographs were removed before this training run (DFU/Extra/excluded_healthy_foot_images.csv); "
         "the results of the run that included them are kept in v2_before_image_cleaning/.",
         "Sources: dfu_results_summary.csv and testset_results/summary.csv."]
for k, t in enumerate(notes): ws.cell(n + k, 1, t).font = Font(name=F, bold=(k == 0), size=9 if k else 10)
wb.save("dfu_results_all_models.xlsx"); print("saved dfu_results_all_models.xlsx")
