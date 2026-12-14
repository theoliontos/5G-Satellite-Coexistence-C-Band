"""
Εκτέλεση των σεναρίων προσομοίωσης (Κεφ. 8) και παραγωγή πραγματικών
αποτελεσμάτων + γραφημάτων. Όλα τα νούμερα προκύπτουν από υπολογισμό.
"""
import json
from pathlib import Path
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from coexistence import (
    Params, thermal_noise_dbw, fspl_db, fss_antenna_gain_dbi,
    m2101_array_gain_db, single_bs_interference,
)

plt.rcParams.update({
    "font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
    "figure.dpi": 110, "savefig.bbox": "tight",
})

NAVY = "#1F3864"
results = {}
p = Params()

# ---------------------------------------------------------------------------
# 8.1 / 8.2  I/N και ισχύς LNB ως συνάρτηση απόστασης (baseline, co-frequency)
# ---------------------------------------------------------------------------
distances = np.logspace(np.log10(200), np.log10(60000), 240)  # 0.2 - 60 km

def sweep_distance(off_axis_deg, bs_gain_db, clutter_db=0.0, scenario="adjacent"):
    pp = Params(); pp.clutter_loss_db = clutter_db
    ion, plnb = [], []
    for d in distances:
        r = single_bs_interference(d, off_axis_deg, pp, bs_gain_toward_fss_db=bs_gain_db,
                                   scenario=scenario)
        ion.append(r["i_over_n_db"]); plnb.append(r["p_in_lnb_dbm"])
    return np.array(ion), np.array(plnb)

# I/N: co-frequency vs adjacent-band (πλευρικός λοβός, off-axis 20deg)
ion_co, _ = sweep_distance(20.0, -3.0, scenario="co")
ion_adj, _ = sweep_distance(20.0, -3.0, scenario="adjacent")
# LNB input: ανεξάρτητο σεναρίου, εξαρτάται από στόχευση δέσμης
ion_main, plnb_main = sweep_distance(20.0, +5.0, scenario="adjacent")   # δυσμενής
ion_side, plnb_side = sweep_distance(20.0, -3.0, scenario="adjacent")   # πλευρικός
ion_null, plnb_null = sweep_distance(20.0, -15.0, scenario="adjacent")  # μηδενισμός

# Ελάχιστη απόσταση όπου I/N <= -10 dB (πλευρικός λοβός)
def min_distance_for_criterion(ion_curve, crit_db):
    idx = np.where(ion_curve <= crit_db)[0]
    return distances[idx[0]] if len(idx) else np.inf

d_min_co = min_distance_for_criterion(ion_co, p.in_criterion_db)
d_min_adj = min_distance_for_criterion(ion_adj, p.in_criterion_db)
# Απόσταση όπου αποφεύγεται κορεσμός LNB (P_in <= sat threshold)
def min_distance_for_lnb(plnb_curve, sat_dbm):
    idx = np.where(plnb_curve <= sat_dbm)[0]
    return distances[idx[0]] if len(idx) else np.inf
d_sat_main = min_distance_for_lnb(plnb_main, p.lnb_sat_input_dbm)
d_sat_side = min_distance_for_lnb(plnb_side, p.lnb_sat_input_dbm)

results["8.2_min_distance"] = {
    "d_min_IN_cofreq_km": round(d_min_co/1000, 2),
    "d_min_IN_adjacent_km": round(d_min_adj/1000, 2),
    "d_sat_LNB_mainbeam_km": round(d_sat_main/1000, 2),
    "d_sat_LNB_sidelobe_km": round(d_sat_side/1000, 2),
    "IN_criterion_db": p.in_criterion_db,
    "lnb_sat_dbm": p.lnb_sat_input_dbm,
}

# --- Figure 8.1: I/N vs distance, co vs adjacent ---
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.semilogx(distances/1000, ion_co, color="#C0392B", lw=2, label="Συν-καναλικό σενάριο")
ax.semilogx(distances/1000, ion_adj, color=NAVY, lw=2, label="Γειτονικών ζωνών (ACLR 45 dB)")
ax.axhline(p.in_criterion_db, color="k", ls="--", lw=1.3, label="Κριτήριο I/N = −10 dB")
ax.set_xlabel("Απόσταση σταθμού βάσης – επίγειου σταθμού (km)")
ax.set_ylabel("Λόγος I/N (dB)")
ax.set_title("Σχήμα 1: Λόγος I/N συναρτήσει απόστασης")
ax.legend(fontsize=9, loc="upper right")
ax.set_ylim(-60, 70)
fig.savefig(FIGURES_DIR / "fig_8_1_in_distance.png"); plt.close(fig)

# --- Figure 8.2: LNB input power vs distance ---
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.semilogx(distances/1000, plnb_main, color="#C0392B", lw=2, label="Δυσμενής στόχευση")
ax.semilogx(distances/1000, plnb_side, color=NAVY, lw=2, label="Πλευρικός λοβός")
ax.axhline(p.lnb_sat_input_dbm, color="k", ls="--", lw=1.3, label="Κατώφλι κορεσμού LNB (−60 dBm)")
ax.set_xlabel("Απόσταση (km)")
ax.set_ylabel("Ισχύς στην είσοδο του LNB (dBm)")
ax.set_title("Σχήμα 2: Ισχύς εισόδου LNB και κατώφλι κορεσμού")
ax.legend(fontsize=9)
fig.savefig(FIGURES_DIR / "fig_8_2_lnb_saturation.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 8.3  Επίδραση εκτός άξονα γωνίας (κατευθυντικότητα κεραίας FSS)
# ---------------------------------------------------------------------------
off_axis = np.linspace(0.5, 60, 200)
g_fss_curve = fss_antenna_gain_dbi(off_axis, p.fss_ant_diameter_m, p.f_ghz)
# I/N σε σταθερή απόσταση 10 km ως συνάρτηση off-axis
d_fixed = 10000.0
ion_vs_off = []
for oa in off_axis:
    r = single_bs_interference(d_fixed, oa, p, bs_gain_toward_fss_db=-3.0, scenario="co")
    ion_vs_off.append(r["i_over_n_db"])
ion_vs_off = np.array(ion_vs_off)
results["8.3_offaxis"] = {
    "g_fss_max_dbi": round(float(g_fss_curve.max()), 1),
    "g_fss_at_15deg_dbi": round(float(fss_antenna_gain_dbi(15.0, p.fss_ant_diameter_m, p.f_ghz)), 1),
    "IN_at_2deg_db": round(float(ion_vs_off[np.argmin(np.abs(off_axis-2))]), 1),
    "IN_at_15deg_db": round(float(ion_vs_off[np.argmin(np.abs(off_axis-15))]), 1),
    "IN_at_40deg_db": round(float(ion_vs_off[np.argmin(np.abs(off_axis-40))]), 1),
}

fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
ax1.plot(off_axis, g_fss_curve, color=NAVY, lw=2)
ax1.set_xlabel("Εκτός άξονα γωνία κεραίας FSS (μοίρες)")
ax1.set_ylabel("Κέρδος κεραίας FSS (dBi)", color=NAVY)
ax1.tick_params(axis="y", labelcolor=NAVY)
ax2 = ax1.twinx(); ax2.grid(False)
ax2.plot(off_axis, ion_vs_off, color="#C0392B", lw=2, ls="--")
ax2.axhline(p.in_criterion_db, color="k", ls=":", lw=1.2)
ax2.set_ylabel("I/N στα 10 km (dB)", color="#C0392B")
ax2.tick_params(axis="y", labelcolor="#C0392B")
ax1.set_title("Σχήμα 3: Κέρδος FSS (S.465) και I/N ως προς την εκτός άξονα γωνία")
fig.savefig(FIGURES_DIR / "fig_8_3_offaxis.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 8.4  Aggregate παρεμβολή από πολλούς σταθμούς βάσης (Monte Carlo)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)

def aggregate_interference(n_bs, radius_km=10.0, n_trials=2000, exclusion_km=1.0):
    """
    Monte Carlo: n_bs σταθμοί τυχαία τοποθετημένοι σε δακτύλιο [exclusion, radius]
    γύρω από τον FSS. Κάθε BS στρέφει δέσμη σε τυχαίο χρήστη -> στατιστικό κέρδος
    προς FSS. Επιστρέφει κατανομή aggregate I/N.
    """
    pp = Params()
    n_dbw = thermal_noise_dbw(pp.bw_fss_mhz*1e6, pp.fss_noise_temp_k)
    agg_in = np.zeros(n_trials)
    for t in range(n_trials):
        # τυχαίες θέσεις
        ang = rng.uniform(0, 2*np.pi, n_bs)
        rad = np.sqrt(rng.uniform((exclusion_km*1000)**2, (radius_km*1000)**2, n_bs))
        i_lin_sum = 0.0
        for k in range(n_bs):
            d = np.hypot(rad[k], pp.bs_height_m - pp.fss_height_m)
            # στατιστικό κέρδος BS προς FSS: δειγματοληψία από τυπική κατανομή πλευρικών λοβών
            # κύρια δέσμη προς τυχαίο χρήστη -> προς FSS συνήθως side lobe
            bs_gain = rng.choice([-3.0, -8.0, -15.0, 5.0], p=[0.4, 0.3, 0.25, 0.05])
            # εκτός άξονα γωνία FSS: εξαρτάται από θέση - απλοποίηση: τυχαία 5-40 μοίρες
            oa = rng.uniform(5, 40)
            r = single_bs_interference(d, oa, pp, bs_gain_toward_fss_db=bs_gain)
            i_lin_sum += 10**(r["i_dbw"]/10)
        agg_in[t] = 10*np.log10(i_lin_sum) - n_dbw
    return agg_in

bs_counts = [1, 3, 5, 10, 20, 50]
agg_stats = {}
agg_dists = {}
for nb in bs_counts:
    a = aggregate_interference(nb, radius_km=10.0, n_trials=1500)
    agg_dists[nb] = a
    agg_stats[nb] = {
        "mean_IN_db": round(float(np.mean(a)), 2),
        "p80_IN_db": round(float(np.percentile(a, 80)), 2),  # 20% του χρόνου υπέρβαση
        "p95_IN_db": round(float(np.percentile(a, 95)), 2),
    }
results["8.4_aggregate"] = agg_stats

fig, ax = plt.subplots(figsize=(7.2, 4.4))
means = [agg_stats[nb]["mean_IN_db"] for nb in bs_counts]
p80 = [agg_stats[nb]["p80_IN_db"] for nb in bs_counts]
ax.plot(bs_counts, means, "o-", color=NAVY, lw=2, label="Μέσο I/N")
ax.plot(bs_counts, p80, "s--", color="#C0392B", lw=2, label="80ό εκατοστημόριο (20% χρόνου)")
ax.axhline(p.in_criterion_db, color="k", ls=":", lw=1.3, label="Κριτήριο −10 dB")
ax.set_xlabel("Πλήθος ενεργών σταθμών βάσης εντός 10 km")
ax.set_ylabel("Αθροιστικό I/N (dB)")
ax.set_title("Σχήμα 4: Αθροιστική παρεμβολή συναρτήσει πυκνότητας δικτύου")
ax.legend(fontsize=9)
fig.savefig(FIGURES_DIR / "fig_8_4_aggregate.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 8.5  Επίδραση guard band + φίλτρου (adjacent-band, μείωση OOB)
# ---------------------------------------------------------------------------
# Μοντέλο: απόσβεση φίλτρου/guard band ως συνάρτηση φασματικού διαχωρισμού.
# Τυπική κλίση roll-off ~ βαθμίδας φίλτρου. Χρησιμοποιούμε ρεαλιστική καμπύλη.
guard_mhz = np.linspace(0, 200, 200)
def filter_rejection_db(sep_mhz, order=5, corner_mhz=20.0):
    """Butterworth-like rejection: 20*order*log10(sep/corner) πέρα από corner."""
    rej = np.where(sep_mhz <= corner_mhz, 0.0,
                   20*order*np.log10(np.maximum(sep_mhz, corner_mhz)/corner_mhz))
    return np.minimum(rej, 80.0)  # πρακτικό όριο 80 dB

# Baseline I/N σε 5 km, δυσμενής, χωρίς φίλτρο
r0 = single_bs_interference(5000.0, 15.0, p, bs_gain_toward_fss_db=-3.0)
in_base = r0["i_over_n_db"]
plnb_base = r0["p_in_lnb_dbm"]
rej = filter_rejection_db(guard_mhz)
in_with = in_base - rej
plnb_with = plnb_base - rej

# Ελάχιστο guard band για συμμόρφωση
gb_for_in = guard_mhz[np.argmax(in_with <= p.in_criterion_db)] if np.any(in_with <= p.in_criterion_db) else np.inf
gb_for_sat = guard_mhz[np.argmax(plnb_with <= p.lnb_sat_input_dbm)] if np.any(plnb_with <= p.lnb_sat_input_dbm) else np.inf
results["8.5_guardband"] = {
    "IN_base_db": round(in_base, 1),
    "guard_for_IN_mhz": round(float(gb_for_in), 1),
    "guard_for_sat_mhz": round(float(gb_for_sat), 1),
}

fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(guard_mhz, in_with, color=NAVY, lw=2, label="I/N με φίλτρο/guard band")
ax.axhline(p.in_criterion_db, color="k", ls="--", lw=1.3, label="Κριτήριο −10 dB")
ax.set_xlabel("Φασματικός διαχωρισμός / guard band (MHz)")
ax.set_ylabel("I/N στα 5 km (dB)")
ax.set_title("Σχήμα 5: Επίδραση guard band και φίλτρου στην παρεμβολή")
ax.legend(fontsize=9)
fig.savefig(FIGURES_DIR / "fig_8_5_guardband.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 8.6  Σύγκριση στρατηγικών mitigation (bar chart) - ελάχιστη απόσταση προστασίας
# ---------------------------------------------------------------------------
def min_sep_distance(bs_gain, clutter_db=0.0, filter_db=0.0, crit="both"):
    """
    Ελάχιστη απόσταση ώστε να ικανοποιούνται τα κριτήρια στο σενάριο
    γειτονικών ζωνών (adjacent). Το φίλτρο δρα πριν το LNB, άρα μειώνει
    ΚΑΙ την ισχύ κορεσμού ΚΑΙ την OOB παρεμβολή.
    """
    pp = Params(); pp.clutter_loss_db = clutter_db
    for d in distances:
        r = single_bs_interference(d, 15.0, pp, bs_gain_toward_fss_db=bs_gain,
                                   scenario="adjacent")
        in_ok = (r["i_over_n_db"] - filter_db) <= pp.in_criterion_db
        sat_ok = (r["p_in_lnb_dbm"] - filter_db) <= pp.lnb_sat_input_dbm
        if crit == "in" and in_ok: return d
        if crit == "sat" and sat_ok: return d
        if crit == "both" and in_ok and sat_ok: return d
    return distances[-1]

strategies = {
    "Καμία τεχνική": min_sep_distance(+5.0),          # δυσμενής στόχευση, χωρίς μέτρα
    "Beamforming (−8 dB)": min_sep_distance(-8.0),
    "Downtilt+null (−15 dB)": min_sep_distance(-15.0),
    "Φίλτρο 30 dB": min_sep_distance(+5.0, filter_db=30.0),
    "Clutter 20 dB": min_sep_distance(+5.0, clutter_db=20.0),
    "Συνδυασμός": min_sep_distance(-15.0, clutter_db=20.0, filter_db=30.0),
}
results["8.6_strategies_km"] = {k: round(v/1000, 2) for k, v in strategies.items()}

fig, ax = plt.subplots(figsize=(7.6, 4.4))
names = list(strategies.keys())
vals = [strategies[k]/1000 for k in names]
colors = [NAVY]*3 + ["#2E86C1", "#28B463", "#C0392B"]
bars = ax.barh(names, vals, color=colors)
ax.set_xlabel("Ελάχιστη απόσταση προστασίας (km)")
ax.set_title("Σχήμα 6: Σύγκριση στρατηγικών μετριασμού")
for b, v in zip(bars, vals):
    ax.text(v+0.1, b.get_y()+b.get_height()/2, f"{v:.1f}", va="center", fontsize=9)
ax.invert_yaxis()
fig.savefig(FIGURES_DIR / "fig_8_6_strategies.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 8.7  Heatmap ασφαλών περιοχών (απόσταση x γωνία ανύψωσης)
# ---------------------------------------------------------------------------
elev_grid = np.linspace(5, 50, 60)
dist_grid = np.linspace(0.5, 20, 80)  # km
IN_map = np.zeros((len(elev_grid), len(dist_grid)))
for i, el in enumerate(elev_grid):
    for j, dk in enumerate(dist_grid):
        pp = Params(); pp.fss_elevation_deg = el
        # off-axis ~ γωνία ανύψωσης (worst case όταν BS στον ορίζοντα)
        oa = el
        r = single_bs_interference(dk*1000, oa, pp, bs_gain_toward_fss_db=-3.0)
        IN_map[i, j] = r["i_over_n_db"]

fig, ax = plt.subplots(figsize=(7.6, 4.6))
im = ax.pcolormesh(dist_grid, elev_grid, IN_map, cmap="RdYlGn_r",
                   vmin=-30, vmax=30, shading="auto")
cs = ax.contour(dist_grid, elev_grid, IN_map, levels=[p.in_criterion_db],
                colors="k", linewidths=2)
ax.clabel(cs, fmt="I/N=−10 dB", fontsize=9)
ax.set_xlabel("Απόσταση BS–FSS (km)")
ax.set_ylabel("Γωνία ανύψωσης FSS (μοίρες)")
ax.set_title("Σχήμα 7: Χάρτης ασφαλών περιοχών λειτουργίας (I/N)")
fig.colorbar(im, ax=ax, label="I/N (dB)")
fig.savefig(FIGURES_DIR / "fig_8_7_heatmap.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# Αποθήκευση όλων των αριθμητικών αποτελεσμάτων
# ---------------------------------------------------------------------------
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(json.dumps(results, ensure_ascii=False, indent=2))
print("\nΠαρήχθησαν figures: 8.1-8.7")
