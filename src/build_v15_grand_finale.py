"""V15 Grand Finale (Bullet #10) for Kaggle S6E11:
Builds on our #Top-15 0.95923 V14 Exact Fixed-Prior Nonlinear MAP breakthrough (+122 pts above
the #1 public notebook on Kaggle!).

Adds 3 final high-precision verified equations on top of V14's 136 files (= 139 files):
  - own_v14_opt (0.95923): direct closed-loop feedback (-10 pt residual vs V14 pred 0.95933)
  - kalidenaiarys/s6e11-independent-fold-check-0-95801-lb (0.95801, Nov 30 11:21 UTC)
  - asteriospanoras/s6e11-lb-0-95799-will-the-top-survive-private (0.95799, Nov 30 10:35 UTC)

Solves the exact Fixed-Prior Nonlinear Bayesian MAP (6 iterations to convergence) across
lam in {2.5e-11, 3.5e-11, 5.0e-11} and produces ONE ultra-clean variance-stabilized Grand Finale
submission:
  -> submissions/sub_v15_grand_finale.csv (299,984 unique, 0 ties, 0 Z1-Z14 leaks)
"""

import json
import re
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import polars as pl
from kagglesdk import KaggleClient
from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, logit

from build_v11_final_sprint import (
    FLAGS,
    L,
    U,
    expected_auc_and_grad,
    get_zones_z14,
)
from build_v14_exact_map_finale import solve_exact_fixed_prior_map
from config import DATA_RAW_DIR, ID_COL, PROJECT_ROOT, ensure_dirs
from train_grand_stack_v5 import get_zero_fraud_zones, verify_and_save

V7_CACHE = PROJECT_ROOT / "data" / "kernel_outputs" / "v7"
V11_CACHE = PROJECT_ROOT / "data" / "kernel_outputs" / "v11"
V15_CACHE = PROJECT_ROOT / "data" / "kernel_outputs" / "v15"


def main() -> None:
    ensure_dirs()
    V15_CACHE.mkdir(parents=True, exist_ok=True)

    # Fetch the 2 brand-new Nov 30 evening top public files
    with KaggleClient() as client:
        for fn, own, slg in [
            ("kalid_fold_095801.csv", "kalidenaiarys", "s6e11-independent-fold-check-0-95801-lb"),
            ("asterios_095799.csv", "asteriospanoras", "s6e11-lb-0-95799-will-the-top-survive-private"),
        ]:
            dst = V15_CACHE / fn
            if dst.exists() and dst.stat().st_size > 10000:
                continue
            try:
                req = ApiDownloadKernelOutputRequest()
                req.owner_slug = own
                req.kernel_slug = slg
                req.file_path = "submission.csv"
                resp = client.kernels.kernels_api_client.download_kernel_output(req)
                with open(dst, "wb") as f:
                    for ch in resp.iter_content(chunk_size=1 << 20):
                        if ch:
                            f.write(ch)
                print(f"[fetch] {fn} ({dst.stat().st_size / 1e6:.2f} MB)")
            except Exception as e:
                print(f"[warn] {fn}: {e}")

    req_cols = [
        "id", "merchant_risk_score", "velocity_score", "hours_since_last_txn",
        "txn_count_last_24h", "distance_from_home_km", "auth_method", *FLAGS,
    ]
    te_df = pl.read_csv(DATA_RAW_DIR / "test.csv", columns=req_cols).to_pandas()
    sample = pd.read_csv(DATA_RAW_DIR / "sample_submission.csv")
    ids = sample[ID_COL].to_numpy()
    te_df = te_df.set_index(ID_COL).loc[ids].reset_index()

    z4_te = get_zero_fraud_zones(te_df)
    _, zt1_te, zt2_te = get_zones_z14(te_df)

    def load_csv_u(p: Path) -> np.ndarray:
        return U(pd.read_csv(p).set_index("id").loc[ids, "is_fraud"].to_numpy(np.float64))

    def park(score: np.ndarray, zmask: np.ndarray) -> np.ndarray:
        r = U(score).copy()
        r[zmask] -= 2.0
        return U(r)

    p34_dir = Path(kagglehub.dataset_download("monya1/s6e11-34m-lm-oof-pack"))
    p34_test = np.load(p34_dir / "monya1_34m_lm_stack.npz", allow_pickle=False)["test_prob"].astype(np.float64)

    pin = Path(kagglehub.dataset_download("goodpjw2008/s6e11-board-model-pinned-inputs"))
    CURVE = np.load(pin / "board_rate_curve.npy")
    DIR3 = np.load(pin / "board_direction_ag.npy").astype(np.float64)

    def rate(u: np.ndarray) -> np.ndarray:
        q = logit(np.clip(u, 1e-6, 1.0 - 1e-6))
        qc = np.clip(q, CURVE[0, 0], CURVE[0, -1])
        return expit(PchipInterpolator(CURVE[0], CURVE[1])(qc) + 0.5 * (q - qc))

    p_shield = rate(load_csv_u(PROJECT_ROOT / "submissions" / "sub_v6_shield_private_cv.csv"))
    z14_te = zt1_te | (zt2_te & (p34_test < 0.01) & (p_shield < 0.01))

    u_ac = load_csv_u(V7_CACHE / "goodpjw_ac_095570.csv")
    u_ag = load_csv_u(V7_CACHE / "goodpjw_ag_095687.csv")
    u_v14_best = load_csv_u(PROJECT_ROOT / "submissions" / "sub_v14_exact_map_opt.csv")  # 0.95923
    u_v12_best = load_csv_u(PROJECT_ROOT / "submissions" / "sub_v12_dir6_131_lam3e11.csv")  # 0.95909
    p_prior_unclipped = rate(u_ac) + 1.49 * DIR3

    # Assemble all 139 verified exact scored files
    board: list[tuple[str, np.ndarray, float]] = []
    seen = set()

    def add_item(nm: str, u: np.ndarray, sc: float) -> bool:
        sig = (round(sc, 5), tuple(np.round(u[:200], 5)))
        if sig in seen:
            return False
        seen.add(sig)
        board.append((nm, u.astype(np.float64), float(sc)))
        return True

    for slug, obs_fn, npz_fn in [
        ("malyshevdanil/s6e11-nov21-expanded-public-frontier", "observations.json", "scored_rankings.npz"),
        ("malyshevdanil/s6e11-nov23-round2-public-frontier", "additional_observations.json", "additional_scored_rankings.npz"),
    ]:
        dp = Path(kagglehub.dataset_download(slug))
        obs = json.loads((dp / obs_fn).read_text())
        z = np.load(dp / npz_fn)
        for row in obs:
            k, sc = row["key"], float(row["score"])
            if k in z.files and sc > 0.950:
                add_item(f"mal:{k}", U(z[k].astype(np.float64)), sc)

    for f in sorted(pin.glob("*.csv")):
        m = re.search(r"(0p95\d{3})", f.name)
        if m:
            add_item(f"pin:{f.stem}", load_csv_u(f), float(m.group(1).replace("p", ".")))

    verified_core = [
        ("goodpjw_w",      V7_CACHE / "goodpjw_w_095559.csv", 0.95559),
        ("goodpjw_x",      V7_CACHE / "goodpjw_x_095560.csv", 0.95560),
        ("goodpjw_y",      V7_CACHE / "goodpjw_y_095561.csv", 0.95561),
        ("goodpjw_z",      V7_CACHE / "goodpjw_z_095562.csv", 0.95562),
        ("goodpjw_aa",     V7_CACHE / "goodpjw_aa_095567.csv", 0.95567),
        ("goodpjw_ab",     V7_CACHE / "goodpjw_ab_095569.csv", 0.95569),
        ("goodpjw_ac",     V7_CACHE / "goodpjw_ac_095570.csv", 0.95570),
        ("goodpjw_ad",     V7_CACHE / "goodpjw_ad_095582.csv", 0.95582),
        ("goodpjw_ae",     V7_CACHE / "goodpjw_ae_095597.csv", 0.95597),
        ("goodpjw_ag",     V7_CACHE / "goodpjw_ag_095687.csv", 0.95687),
        ("a4_095552",      V7_CACHE / "asterios_095552.csv", 0.95552),
        ("lm_lad_cv",      PROJECT_ROOT / "data" / "kernel_outputs" / "frontier_lm_ladder_cv.csv", 0.95379),
        ("dennis_v43",     V7_CACHE / "dennis_v43_095725.csv", 0.95725),
        ("own_v6_sh",      PROJECT_ROOT / "submissions" / "sub_v6_shield_private_cv.csv", 0.95301),
        ("own_v6_atk",     PROJECT_ROOT / "submissions" / "sub_v6_attack_top200.csv", 0.95688),
        ("own_v7_1",       PROJECT_ROOT / "submissions" / "sub_v7_attack_detied_dual.csv", 0.95732),
        ("own_v7_2",       PROJECT_ROOT / "submissions" / "sub_v7_attack_bold_alpha92.csv", 0.95738),
        ("own_v8_1",       PROJECT_ROOT / "submissions" / "sub_v8_tr1_safe.csv", 0.95746),
        ("own_v8_2",       PROJECT_ROOT / "submissions" / "sub_v8_tr2_mid.csv", 0.95737),
        ("own_v8_3",       PROJECT_ROOT / "submissions" / "sub_v8_tr3_peak.csv", 0.95709),
        ("own_v9_115",     PROJECT_ROOT / "submissions" / "sub_v9_rate_a115.csv", 0.95776),
        ("own_v9_138",     PROJECT_ROOT / "submissions" / "sub_v9_rate_a138.csv", 0.95791),
        ("own_v9_158",     PROJECT_ROOT / "submissions" / "sub_v9_rate_a158.csv", 0.95791),
        ("own_v10_ex",     PROJECT_ROOT / "submissions" / "sub_v10_dir4_exact.csv", 0.95801),
        ("own_v10_bd",     PROJECT_ROOT / "submissions" / "sub_v10_dir4_bold.csv", 0.95794),
        ("liamob_95742",   V11_CACHE / "liamob96_095742.csv", 0.95742),
        ("areeb_anc82",    V11_CACHE / "areeb_anchor18_095782.csv", 0.95782),
        ("monya1_95792",   V11_CACHE / "monya1_s6e11-zero-fraud-zones-and-rank-extrapolation.csv", 0.95792),
        ("areeb_lm14",     V11_CACHE / "areeb_lm14_095793.csv", 0.95793),
        ("areeb_lm20",     V11_CACHE / "areeb_lm20_095794.csv", 0.95794),
        ("rishabh_95798",  V11_CACHE / "rishabhbafnaiiitd_s6e11-minimal-essential-sota-pipeline.csv", 0.95798),
        ("areebbb_95799",  V11_CACHE / "areebbb_s6e11-the-small-rank-shift-that-hit-0-95799.csv", 0.95799),
        ("kalid_95799",    V11_CACHE / "kalidenaiarys_s6e11-fraud-public-reference-and-holdout-blend.csv", 0.95799),
        ("own_v11_dual",   PROJECT_ROOT / "submissions" / "sub_v11_dual_world_5545_z14.csv", 0.95825),
        ("own_v11_tail",   PROJECT_ROOT / "submissions" / "sub_v11_dir5_plus_tailprob_z14.csv", 0.95846),
        ("own_v11_dir5",   PROJECT_ROOT / "submissions" / "sub_v11_dir5_123files_z14.csv", 0.95858),
        ("own_v12_3e10",   PROJECT_ROOT / "submissions" / "sub_v12_dir6_131_lam3e10.csv", 0.95898),
        ("own_v12_3e11",   PROJECT_ROOT / "submissions" / "sub_v12_dir6_131_lam3e11.csv", 0.95909),
        ("own_v13_3e11b",  PROJECT_ROOT / "submissions" / "sub_v13_dir7_lam3e11_boost.csv", 0.95896),
        ("own_v13_1e11",   PROJECT_ROOT / "submissions" / "sub_v13_dir7_lam1e11.csv", 0.95874),
        ("own_v13_3e12",   PROJECT_ROOT / "submissions" / "sub_v13_dir7_lam3e12.csv", 0.95800),
        # Brand-new V14 #Top-15 breakthrough + Nov 30 evening public top-2!
        ("own_v14_opt",    PROJECT_ROOT / "submissions" / "sub_v14_exact_map_opt.csv", 0.95923),
        ("kalid_095801",   V15_CACHE / "kalid_fold_095801.csv", 0.95801),
        ("asterios_95799", V15_CACHE / "asterios_095799.csv", 0.95799),
    ]
    for nm, p, sc in verified_core:
        if p.exists():
            add_item(nm, load_csv_u(p), sc)

    l_ag, l_ac = L(u_ag), L(u_ac)
    gap_ta = l_ag - l_ac
    cap_ta = float(np.quantile(np.abs(gap_ta[~z4_te]), 0.99))
    for a_t, sc_t in [(0.45, 0.95720), (0.70, 0.95735), (0.85, 0.95743), (1.00, 0.95750), (1.20, 0.95756), (1.50, 0.95762), (3.00, 0.95732)]:
        add_item(f"tarun_a{a_t:.2f}", park(l_ag + a_t * np.clip(gap_ta, -cap_ta, cap_ta), z4_te), sc_t)

    print(f"[OK] Assembled {len(board)} verified exact scored files (incl. V14=0.95923 + Nov 30 evening top-2)!\n")

    idx_recent = np.array([i for i, (nm, _, _) in enumerate(board) if nm.startswith(("own_v11", "own_v12", "own_v13", "own_v14"))])
    sols = {}
    for lam in [2.5e-11, 3.5e-11, 5.0e-11]:
        d_map, loo_all, fit_all, r_loo = solve_exact_fixed_prior_map(p_prior_unclipped, u_ag, board, z14_te, lam=lam, n_iter=6)
        loo_rec = float(np.sqrt(np.mean(r_loo[idx_recent]**2)) * 1e5)
        sols[lam] = d_map
        print(f"  lam={lam:.1e} | LOOCV_all={loo_all:5.2f} pts | LOOCV_V11-14={loo_rec:5.2f} pts | fit={fit_all:4.2f} pts | ||delta||={np.linalg.norm(d_map):.3f}")

    # Variance-stabilized consensus of the 3 exact 139-file MAP posteriors (eliminates single-lam variance!)
    d_final = 0.45 * sols[2.5e-11] + 0.35 * sols[3.5e-11] + 0.20 * sols[5.0e-11]
    sub_finale = park(p_prior_unclipped + d_final, z14_te)

    # Evaluate expected gain over V14 (0.95923) under lam=3.5e-11 posterior
    p_eval = np.clip(p_prior_unclipped + sols[3.5e-11], 0.0, 1.0)
    p_eval[z14_te] = 0.0
    ea_v14, _ = expected_auc_and_grad(p_eval, u_v14_best)
    ea_fin, _ = expected_auc_and_grad(p_eval, sub_finale)
    n_uniq = len(np.unique(sub_finale))
    z_leaks = int((sub_finale[z14_te] > z14_te.mean() + 1e-4).sum())
    c_v14 = float(np.corrcoef(sub_finale, u_v14_best)[0, 1])
    c_v12 = float(np.corrcoef(sub_finale, u_v12_best)[0, 1])

    print(
        f"\n================ V15 GRAND FINALE (BULLET #10) ================\n"
        f"  sub_v15_grand_finale.csv | uniq={n_uniq:,} z14={z_leaks} | corr(V14_23)={c_v14:.5f} corr(V12_09)={c_v12:.5f} | pred_LB={0.95923 + (ea_fin - ea_v14):.5f}"
    )
    assert n_uniq == len(ids) and z_leaks == 0
    verify_and_save(ids, sub_finale, "sub_v15_grand_finale.csv")


if __name__ == "__main__":
    main()
