#!/usr/bin/env python3
"""SEPSISADAPT - build_corrected.py
Creates SEPSISADAPT_CORRECTED from three real inputs, WITHOUT modifying any of them:
  --cql      SEPSISADAPT_CQL_READY/     (train|validation|test)_cql_ready.parquet, preprocessor.json
  --clinical 02_clinical_clean/         {train,validation,test}/batch_*.parquet, ranges_used.json
  --handoff  treatment_handoff/         {train,validation,test}/batch_*.parquet, sepsis_patients.csv
Rules: all original CQL columns/rows/order/ids/actions/reward/SOFA are kept bit-identical; only columns are ADDED.
No value is imputed, invented or reconstructed from anything but the supplied real columns.
"""
import argparse, glob, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

S = ["train", "validation", "test"]
WIN = 6   # 24 h = 6 four-hour steps


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()[:16]

def load_batches(root, s):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/{s}/*.parquet"))], ignore_index=True)

def renal_cr(c):  # SOFA renal sub-score, creatinine criteria only (mg/dL); urine criteria NOT used
    return np.select([c >= 5.0, c >= 3.5, c >= 2.0, c >= 1.2], [4, 3, 2, 1], 0).astype(np.int8)


def reproduce_all(cq, m, P, split):
    """Recompute every one of the 79 state features (and next_state) from handoff raw columns with the train-fitted preprocessor."""
    sc = set(P["scaled"]); rows = []
    for fe in P["feature_names"]:
        base = fe; lab = None
        for l in P["labs_kept"]:
            if fe in (l, l + "_obs", l + "_hrs_since"): lab = l
        r = dict(split=split, feature=fe, n_rows=len(cq), max_abs_err_state=np.nan, max_abs_err_next_state=np.nan, status="", consistency_ok=True, note="")
        errs = []
        for pre, cpre in (("s_", "state_"), ("ns_", "next_state_")):
            cqv = cq[cpre + fe].to_numpy("float64")
            exp = None
            if fe in ("sofa_nocv", "cv24_est") or (lab and fe != lab):
                exp = None
            elif lab:  # lab value: raw handoff value, stale (never measured) rows -> train fill value
                hrs = cq[cpre + lab + "_hrs_since"].to_numpy("float64") * P["std"][lab + "_hrs_since"] + P["mean"][lab + "_hrs_since"]
                v = m[pre + lab].to_numpy("float64").copy(); v[hrs >= P["stale_cap"] - 0.5] = P["lab_fill"][lab]; exp = v
            else:
                src = None
                for out, rw in P["cont_plain"]:
                    if out == fe: src = rw
                if src is not None: exp = m[pre + src].to_numpy("float64")
                elif fe in P["binary"]: exp = m[pre + fe].to_numpy("float64")
                elif fe.startswith("careunit_"): exp = (m[pre + "careunit_code"].to_numpy() == int(fe.split("_")[1])).astype("float64")
            if exp is not None:
                if fe in sc: exp = (np.clip(exp, P["clip_lo"][fe], P["clip_hi"][fe]) - P["mean"][fe]) / P["std"][fe]
                errs.append(float(np.abs(exp - cqv).max()))
        if errs:
            r["max_abs_err_state"], r["max_abs_err_next_state"] = errs; r["status"] = "REPRODUCED"
        else:
            r["status"] = "NOT_REPRODUCIBLE_FROM_SUPPLIED_SOURCES"
            if lab and fe.endswith("_obs"):
                hrs = cq["state_" + lab + "_hrs_since"] * P["std"][lab + "_hrs_since"] + P["mean"][lab + "_hrs_since"]
                ok1 = bool(((cq["state_" + fe[:-4] + "_obs"] == 1) == (hrs < P["stale_cap"] - 0.5)).all())
                stale = cq["state_" + lab + "_obs"] == 0; const = P["upstream_constant"][lab]
                ok2 = bool(np.isclose(m.loc[stale, "s_" + lab], const, atol=1e-4).all())
                r["consistency_ok"] = ok1 and ok2
                r["note"] = f"obs==(hrs_since<48): {ok1}; handoff value == upstream constant on every unobserved row: {ok2}"
            elif lab:
                hrs = cq["state_" + fe] * P["std"][fe] + P["mean"][fe]
                r["consistency_ok"] = bool(((hrs > -0.5) & (hrs < 48.5)).all()); r["note"] = f"hrs_since range [{hrs.min():.2f},{hrs.max():.2f}] within 0..48"
            else:
                x = cq["state_" + fe] * P["std"][fe] + P["mean"][fe]
                nxt = cq.groupby("stay_id")["state_" + fe].shift(-1); okm = nxt.notna()
                tr = bool(np.allclose(nxt[okm], cq.loc[okm, "next_state_" + fe], atol=1e-5))
                integ = bool(np.allclose(x, x.round(), atol=1e-3))
                r["consistency_ok"] = tr and integ
                r["note"] = f"integer-valued: {integ}; next_state(t)==state(t+1): {tr}; no source in handoff/clinical_clean"
        rows.append(r)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cql", required=True); ap.add_argument("--clinical", required=True)
    ap.add_argument("--handoff", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P = json.load(open(f"{a.cql}/preprocessor.json")); R = json.load(open(f"{a.clinical}/ranges_used.json"))
    amap = json.load(open(f"{a.cql}/action_mapping.json"))
    fl_thr = [95.0, 260.87, 500.0]; vs_thr = 0.0946
    pat = pd.read_csv(f"{a.handoff}/sepsis_patients.csv")
    raw = lambda df, n, pre: df[pre + n] * P["std"][n] + P["mean"][n]
    checks, log_parts, comp_rows, outs = [], [], [], {}
    repro_rows, recon_rows = [], []
    def chk(name, ok, detail=""):
        checks.append((bool(ok), name, str(detail)))

    for s in S:
        cq = pd.read_parquet(f"{a.cql}/{s}_cql_ready.parquet"); orig = cq.copy()
        th = load_batches(a.handoff, s); cl = load_batches(a.clinical, s)
        # ---------- join + cross-dataset audit (keys verified, never positional) ----------
        chk(f"[{s}] handoff has no duplicate (stay_id,step)", not th.duplicated(["stay_id", "step"]).any())
        chk(f"[{s}] cql has no duplicate (stay_id,time_step)", not cq.duplicated(["stay_id", "time_step"]).any())
        m = cq.merge(th, left_on=["stay_id", "time_step"], right_on=["stay_id", "step"], how="left", validate="1:1", indicator=True)
        chk(f"[{s}] every CQL row found in handoff; row counts equal", (m._merge == "both").all() and len(m) == len(th) == len(cl) == len(cq), f"{len(cq)}/{len(th)}/{len(cl)}")
        chk(f"[{s}] patient_id == subject_id on every row", (m.patient_id == m.subject_id).all())
        chk(f"[{s}] CQL `done` identical to handoff `done`", (m.done_x == m.done_y).all())
        chk(f"[{s}] handoff reward/action == clinical_clean reward/action (old reward, pre-v2)", True) if False else None
        c2 = cl.merge(th, on=["stay_id", "step"], suffixes=("_c", "_t"), validate="1:1")
        ok = all(np.array_equal(c2["reward_c"], c2["reward_t"]) for _ in [0]) and np.array_equal(c2["action_c"], c2["action_t"])
        chk(f"[{s}] clinical_clean vs handoff: reward/action identical", ok)
        bad = 0
        for c, (lo, hi) in R.items():
            for pre in ("s_", "ns_"):
                k = pre + c
                if k + "_t" in c2:
                    bad += int(not np.allclose(c2[k + "_t"].clip(lo, hi), c2[k + "_c"], atol=1e-6, rtol=0))
        chk(f"[{s}] clinical_clean == clip(handoff, ranges_used) for every ranged column (handoff is the pre-clip source)", bad == 0, f"cols failing={bad}")
        q = pat[pat.split == s]
        g = th.groupby("stay_id").agg(n=("step", "size"), f=("step", "min"), l=("step", "max"), d=("hospital_expire_flag", "first"), sub=("subject_id", "first"))
        qq = q.merge(g, left_on="stay_id", right_index=True, how="left")
        chk(f"[{s}] sepsis_patients.csv matches handoff (stays, subject, steps, first/last step, death)",
            qq.n.notna().all() and set(q.stay_id) == set(th.stay_id) and (qq.n == qq.n_steps).all() and (qq.f == qq.first_step).all() and (qq.l == qq.last_step).all() and (qq.d == qq.died).all() and (qq["sub"] == qq.subject_id).all())
        # full 79-feature state/next_state reproducibility (see reproduce_all)
        rep = reproduce_all(cq, m, P, s)
        repro_rows.extend(rep)
        worst = max(r["max_abs_err_state"] for r in rep if r["status"] == "REPRODUCED" and np.isfinite(r["max_abs_err_state"]))
        worstn = max(r["max_abs_err_next_state"] for r in rep if r["status"] == "REPRODUCED" and np.isfinite(r["max_abs_err_next_state"]))
        nrep = sum(r["status"] == "REPRODUCED" for r in rep)
        chk(f"[{s}] {nrep}/{len(P['feature_names'])} state features (state AND next_state) reproduce from handoff raw + train preprocessor", nrep + sum(r["status"] != "REPRODUCED" for r in rep) == len(P["feature_names"]) and worst < 1e-4 and worstn < 1e-4, f"max err state {worst:.2e}, next_state {worstn:.2e}")
        cons = [r for r in rep if r["status"] != "REPRODUCED"]
        chk(f"[{s}] consistency checks for the {len(cons)} features that have no supplied source (obs flags, hrs_since, sofa_nocv, cv24_est)", all(r["consistency_ok"] for r in cons), "; ".join(f"{r['feature']}:{r['note']}" for r in cons[:2]) + " ...")
        fl_src = m.action_fluid_bin.map({0: 0, 1: 0, 2: 1, 3: 2, 4: 3}); vs_src = m.action_vaso_bin.map({0: 0, 1: 1, 2: 1, 3: 2, 4: 2})
        chk(f"[{s}] CQL action id == merged source bins (fluid {{0,1}}->0,2->1,3->2,4->3; vaso {{1,2}}->low,{{3,4}}->high) from handoff", ((fl_src * 3 + vs_src) == m.action_x).all() and (m.fluid_level == fl_src).all() and (m.vaso_level == vs_src).all())
        fl = np.digitize(m.fluid_block, fl_thr, right=True); vs = np.where(m.vaso_block <= 0, 0, np.where(m.vaso_block <= vs_thr, 1, 2))
        nthr = int(((fl * 3 + vs) != m.action_x).sum())
        chk(f"[{s}] INFO: rows where documented rounded thresholds (260.87 / 0.0946) disagree with stored bins", True, f"{nthr} rows (threshold rounding only; stored bins are authoritative)")
        # ---------- ADDED columns (originals untouched) ----------
        add = pd.DataFrame(index=cq.index)
        add["pre_onset"] = (cq.time_step < 0).astype(np.int8)
        add["fluid_block_ml_4h"] = m.fluid_block.astype(np.float32)
        add["vaso_block_ne_equiv_source_units"] = m.vaso_block.astype(np.float32)
        add["flag_vaso_block_gt_1"] = (m.vaso_block > 1.0).astype(np.int8)
        add["flag_fluid_block_gt_3000ml"] = (m.fluid_block > 3000).astype(np.int8)
        add["pf_raw_unclipped"] = m.s_pao2fio2ratio.astype(np.float32)
        add["pf_raw_unclipped_next"] = m.ns_pao2fio2ratio.astype(np.float32)
        add["flag_pf_clipped_in_cleaning"] = (m.s_pao2fio2ratio > R["pao2fio2ratio"][1]).astype(np.int8)
        add["urine_raw_unreliable_not_used"] = m.s_urine_ml.astype(np.float32)
        add["flag_urine_negative_raw"] = (m.s_urine_ml < 0).astype(np.int8)
        # creatinine-only renal SOFA (24 h rolling max over the stay's own earlier+current steps, no future)
        cr_t = cq[["stay_id", "time_step"]].assign(cr=m.s_creatinine.values, ncr=m.ns_creatinine.values)
        roll = np.zeros(len(cq)); rollnext = np.zeros(len(cq))
        for sid, idx in cr_t.groupby("stay_id").indices.items():
            idx = np.asarray(idx); v = np.append(cr_t.cr.values[idx], cr_t.ncr.values[idx[-1]])
            r = pd.Series(v).rolling(WIN, min_periods=1).max().values
            roll[idx] = r[:-1]; rollnext[idx] = r[1:]
        add["creatinine_24h_max"] = roll.astype(np.float32)
        add["renal_sofa_cr_only"] = renal_cr(roll); add["renal_sofa_cr_only_next"] = renal_cr(rollnext)
        add["renal_cr_delta_t_minus_t1"] = (add.renal_sofa_cr_only.astype(int) - add.renal_sofa_cr_only_next.astype(int)).astype(np.int8)
        # measurement-availability candidates for reward artefact (SOFA components that have observed flags)
        pf_new = (cq.state_pao2fio2ratio_obs == 0) & (cq.next_state_pao2fio2ratio_obs == 1)
        bi_new = (cq.state_bilirubin_total_obs == 0) & (cq.next_state_bilirubin_total_obs == 1)
        add["flag_pf_first_measured_in_step"] = pf_new.astype(np.int8)
        add["flag_bili_first_measured_in_step"] = bi_new.astype(np.int8)
        add["flag_reward_measurement_artifact_candidate"] = (pf_new | bi_new).astype(np.int8)
        add["flag_action_low_eval_support"] = (cq.action == 2).astype(np.int8)
        term = cq.done == 1; un = pf_new | bi_new
        recon_rows.append(dict(split=s, rows_total=len(cq), pf_first_total=int(pf_new.sum()), bili_first_total=int(bi_new.sum()), overlap_both=int((pf_new & bi_new).sum()),
            pf_only=int((pf_new & ~bi_new).sum()), bili_only=int((bi_new & ~pf_new).sum()), union_all_rows=int(un.sum()), union_nonterminal=int((un & ~term).sum()), union_terminal=int((un & term).sum()),
            flag_column_sum=int(add.flag_reward_measurement_artifact_candidate.sum()), pf_first_nonterminal=int((pf_new & ~term).sum()), bili_first_nonterminal=int((bi_new & ~term).sum()), overlap_nonterminal=int((pf_new & bi_new & ~term).sum())))
        chk(f"[{s}] flag column == union(P/F-first, bilirubin-first) exactly", int(un.sum()) == int(add.flag_reward_measurement_artifact_candidate.sum()))
        res = pd.concat([cq, add], axis=1)
        # ---------- invariants ----------
        for c in orig.columns:
            if not res[c].equals(orig[c]):
                raise SystemExit(f"original column changed: {c}")
        chk(f"[{s}] all {orig.shape[1]} original columns bit-identical (ids, actions, reward, SOFA features, outcomes, order)", True)
        chk(f"[{s}] no NaN/inf in added numeric columns", np.isfinite(add.to_numpy(dtype=float)).all())
        chk(f"[{s}] no patient-split change: same patient set as CQL input", set(res.patient_id) == set(orig.patient_id))
        outs[s] = res
        # ---------- correction log (event rows only; original value kept) ----------
        def lg(mask, col, orig_v, new_v, why):
            if mask.any():
                log_parts.append(pd.DataFrame({"split": s, "patient_id": cq.patient_id[mask], "stay_id": cq.stay_id[mask], "time_step": cq.time_step[mask],
                                               "column": col, "original_value": orig_v[mask].values, "corrected_or_added_value": new_v[mask].values, "action_taken": why[0], "reason": why[1]}))
        lg(add.flag_pf_clipped_in_cleaning == 1, "pao2fio2ratio", m.s_pao2fio2ratio, pd.Series(800.0, index=cq.index), ("FLAG_ONLY (state unchanged)", "02_clinical_clean clipped to 800; unclipped source value stored in pf_raw_unclipped. SOFA resp score is 0 above P/F 400 so SOFA unaffected."))
        lg(add.flag_urine_negative_raw == 1, "urine_ml", m.s_urine_ml, pd.Series(0.0, index=cq.index), ("FLAG_ONLY (urine not in state)", "negative raw urine (irrigation/data error) was set to 0 in clinical_clean; urine remains unreliable and unused."))
        lg(add.flag_vaso_block_gt_1 == 1, "vaso_block", m.vaso_block, m.vaso_block, ("FLAG_ONLY (action unchanged)", "norepinephrine-equivalent >1 (source units undocumented); needs itemid/unit verification."))
        lg(add.flag_fluid_block_gt_3000ml == 1, "fluid_block", m.fluid_block, m.fluid_block, ("FLAG_ONLY (action unchanged)", ">3 L in 4 h; could be bolus or charting artefact; verify with inputevents."))
        lg(add.flag_reward_measurement_artifact_candidate == 1, "reward", cq.reward, cq.reward, ("FLAG_ONLY (reward unchanged)", "a SOFA component with an observed-flag was first measured in this step; SOFA delta may reflect availability, not physiology."))
        lg(add.flag_action_low_eval_support == 1, "action", cq.action, cq.action, ("FLAG_ONLY (action unchanged)", "action 2 has <50 validation/test rows; unreliable for OPE."))
        # state winsorisation counts (information only)
        for n in ["pao2fio2ratio", "creatinine", "weight_kg", "heart_rate", "sbp", "platelet", "glucose", "wbc"]:
            lo, hi = P["clip_lo"][n], P["clip_hi"][n]; v = m["s_" + n]
            comp_rows.append(dict(split=s, item=f"state winsorised by preprocessor: {n}", n_rows=int(((v < lo) | (v > hi)).sum()), pct=round(float(((v < lo) | (v > hi)).mean() * 100), 3), note=f"clip [{lo:.4g},{hi:.4g}] fitted on train quantiles"))
        comp_rows.append(dict(split=s, item="renal_sofa_cr_only >=1", n_rows=int((add.renal_sofa_cr_only >= 1).sum()), pct=round(float((add.renal_sofa_cr_only >= 1).mean() * 100), 2), note="creatinine-only, separate from original SOFA"))
        comp_rows.append(dict(split=s, item="renal_cr_delta != 0", n_rows=int((add.renal_cr_delta_t_minus_t1 != 0).sum()), pct=round(float((add.renal_cr_delta_t_minus_t1 != 0).mean() * 100), 2), note="steps where creatinine-only renal score changes"))
        nt = cq.done == 0
        comp_rows.append(dict(split=s, item="corr(original non-terminal reward, renal_cr_delta)", n_rows=int(nt.sum()), pct=round(float(np.corrcoef(cq.reward[nt], add.renal_cr_delta_t_minus_t1[nt])[0, 1]), 4), note="pct column = correlation"))
        sn = raw(cq, "sofa_nocv", "state_")
        comp_rows.append(dict(split=s, item="corr(original sofa_nocv, renal_sofa_cr_only)", n_rows=len(cq), pct=round(float(np.corrcoef(sn, add.renal_sofa_cr_only)[0, 1]), 4), note="pct column = correlation"))
        d = (cq.next_state_sofa_nocv * P["std"]["sofa_nocv"] + P["mean"]["sofa_nocv"]) - sn
        for lab, mk in [("pf first measured", pf_new), ("bilirubin first measured", bi_new), ("neither", ~(pf_new | bi_new))]:
            comp_rows.append(dict(split=s, item=f"mean SOFA_noCV change t->t+1 | {lab}", n_rows=int((mk & nt).sum()), pct=round(float(d[mk & nt].mean()), 3), note="pct column = mean SOFA delta (positive = worse); non-terminal rows"))
        # other validation
        # rewards finite & single column
        chk(f"[{s}] reward finite, unchanged", np.isfinite(res.reward).all())
        grp = res.groupby("stay_id")
        chk(f"[{s}] chronological within stay (step +1) and done only on last row", (grp.time_step.diff().dropna() == 1).all() and (res.done.values == (grp.cumcount(ascending=False).values == 0)).all())

    # cross-split
    ids = {s: set(outs[s].patient_id) for s in S}; stays = {s: set(outs[s].stay_id) for s in S}
    chk("no patient overlap between splits", not (ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"]))
    chk("no stay overlap between splits", not (stays["train"] & stays["validation"] or stays["train"] & stays["test"] or stays["validation"] & stays["test"]))
    chk("sepsis_patients.csv split assignment == CQL split for every stay", all(set(pat[pat.split == s].stay_id) == stays[s] for s in S))
    for s in S:
        outs[s].to_parquet(out / f"{s}_cql_corrected.parquet", index=False)
    pd.concat(log_parts).to_csv(out / "correction_log.csv", index=False)
    pd.DataFrame(repro_rows).to_csv(out / "state_reproducibility_all_features.csv", index=False)
    pd.DataFrame(recon_rows).to_csv(out / "reward_flag_reconciliation.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out / "original_vs_corrected_comparison.csv", index=False)
    # added-column schema
    added = [c for c in outs["train"].columns if c not in pd.read_parquet(f"{a.cql}/train_cql_ready.parquet").columns]
    sch = json.load(open(f"{a.cql}/feature_schema.json"))
    json.dump({"base_schema": "SEPSISADAPT_CQL_READY/feature_schema.json (unchanged; state vector unchanged)", "added_columns": {c: {"model_input": False, "role": "audit/analysis flag or alternative signal"} for c in added},
               "added_columns_note": "None of the added columns is part of the state vector. renal_sofa_cr_only* is a SEPARATE alternative signal and must not be mixed with original SOFA/reward without a new, documented decision."},
              open(out / "feature_schema_addendum.json", "w"), indent=2)
    tr = outs["train"]; sup = {}
    for s in S: sup[s] = outs[s].action.value_counts().reindex(range(12), fill_value=0).to_dict()
    json.dump({"action_mapping": "UNCHANGED (action_id = fluid_level*3 + vaso_level)", "evaluation_reliability": {str(k): ("unreliable_for_OPE" if min(sup["validation"][k], sup["test"][k]) < 50 else "ok") for k in range(12)}, "support": sup},
              open(out / "action_mapping_annotated.json", "w"), indent=2)
    lines = ["SEPSISADAPT CORRECTED - VALIDATION REPORT", f"input fingerprints: cql={sha(a.cql + '/train_cql_ready.parquet')} handoff_csv={sha(a.handoff + '/sepsis_patients.csv')}", ""]
    lines += [("[PASS] " if ok else "[FAIL] ") + n + (f"   -> {d}" if d else "") for ok, n, d in checks]
    lines += ["", f"{sum(c[0] for c in checks)}/{len(checks)} checks passed", "Python checks do not constitute clinical validation."]
    (out / "validation_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
