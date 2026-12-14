"""
Υπολογιστικό εργαλείο αξιολόγησης παρεμβολής 5G/IMT -> FSS στη ζώνη C.

Τα μοντέλα βασίζονται σε δημόσια τεκμηριωμένες πηγές:
- ITU-R P.452 (free-space + απλοποιημένη clutter/διάχυση) για διάδοση
- ITU-R M.2101 (μοντέλο AAS σταθμού βάσης) - σύνθετο διάγραμμα συστοιχίας
- ITU-R S.465 (διάγραμμα κεραίας επίγειου σταθμού FSS)
- Κριτήριο προστασίας I/N = -10 dB (long-term, ITU-R SF.1486 / S.1432)
- Κατώφλι κορεσμού LNB (Lagunas et al. 2020, IEEE Access)

Ο κώδικας είναι ντετερμινιστικός όπου γίνεται και χρησιμοποιεί Monte Carlo
μόνο για την aggregate παρεμβολή με στατιστική στόχευση δεσμών AAS.
"""

import numpy as np

# ----------------------------------------------------------------------------
# Σταθερές
# ----------------------------------------------------------------------------
BOLTZMANN_DBW = -228.6  # dBW/(K*Hz), 10*log10(k)
C = 299_792_458.0       # m/s


# ----------------------------------------------------------------------------
# Παράμετροι σεναρίου (dataclass-like μέσω dict για ευκολία σειριοποίησης)
# ----------------------------------------------------------------------------
class Params:
    """Κεντρικές παραδοχές του σεναρίου αναφοράς (Κεφ. 7.3)."""
    # --- Συχνότητα / εύρος ---
    f_ghz = 3.6                      # κεντρική συχνότητα λειτουργίας (GHz)
    bw_imt_mhz = 100.0               # εύρος καναλιού IMT (MHz)
    bw_fss_mhz = 36.0                # εύρος τυπικού δορυφορικού αναμεταδότη (MHz)

    # --- Σταθμός βάσης IMT (macro, ITU-R M.2292 / M.2101) ---
    # Τυπικό macro AAS 8x8 στα 3.5 GHz: EIRP κύριας δέσμης ~78 dBm (M.2101/M.2292).
    # Peak array gain = 10log10(64) + 5 = ~23 dBi -> conducted ~55 dBm.
    bs_tx_power_dbm = 78.0           # συνολική EIRP κύριας δέσμης (dBm) τυπικό macro AAS
    bs_height_m = 25.0
    bs_array_rows = 8                # συστοιχία 8x8 στοιχείων (M.2101)
    bs_array_cols = 8
    bs_element_gain_dbi = 5.0        # κέρδος μεμονωμένου στοιχείου
    bs_mech_downtilt_deg = 6.0       # μηχανική/ηλεκτρική κλίση προς τα κάτω

    # --- Επίγειος σταθμός FSS (ITU-R S.465) ---
    fss_ant_diameter_m = 2.4
    fss_ant_eff = 0.65
    fss_elevation_deg = 15.0         # γωνία ανύψωσης προς GEO (worst-case, M.2161)
    fss_height_m = 3.0
    fss_g_t_db_per_k = 20.0          # τυπικό G/T επίγειου σταθμού C-band
    fss_noise_temp_k = 100.0         # θερμοκρασία θορύβου συστήματος (K)

    # --- LNB ---
    lnb_gain_db = 60.0
    lnb_sat_input_dbm = -60.0        # κατώφλι κορεσμού στην είσοδο (Lagunas)
    lnb_passband_mhz = 800.0         # ευρυζωνικό πρώτο στάδιο 3.4-4.2 GHz

    # --- Κριτήρια προστασίας ---
    in_criterion_db = -10.0          # long-term I/N (SF.1486)
    protection_margin_db = 10.0      # ρεαλιστικό περιθώριο LNB (Lagunas)

    # --- Περιβάλλον ---
    clutter_loss_db = 0.0            # προαιρετική απώλεια περιβάλλοντος (P.2108)


def thermal_noise_dbw(bw_hz, temp_k):
    """Θερμικός θόρυβος N = k*T*B σε dBW."""
    return BOLTZMANN_DBW + 10*np.log10(temp_k) + 10*np.log10(bw_hz)


def fspl_db(distance_m, f_ghz):
    """Απώλεια ελευθέρου χώρου (dB). d σε m, f σε GHz."""
    d = np.maximum(distance_m, 1.0)
    return 20*np.log10(d) + 20*np.log10(f_ghz*1e9) + 20*np.log10(4*np.pi/C)


# ----------------------------------------------------------------------------
# Μοντέλα κεραιών
# ----------------------------------------------------------------------------
def fss_antenna_gain_dbi(off_axis_deg, diameter_m, f_ghz, eff=0.65):
    """
    Διάγραμμα κεραίας επίγειου σταθμού FSS κατά ITU-R S.465.
    Επιστρέφει κέρδος (dBi) ως συνάρτηση της εκτός άξονα γωνίας.
    """
    lam = C / (f_ghz*1e9)
    d_over_lam = diameter_m / lam
    gmax = 10*np.log10(eff * (np.pi*d_over_lam)**2)

    phi = np.abs(np.asarray(off_axis_deg, dtype=float))
    # Όριο εφαρμογής S.465
    phi_min = max(1.0, 100*lam/diameter_m)

    g = np.empty_like(phi)
    # Κύριος λοβός (προσέγγιση): μέχρι phi_min χρησιμοποιούμε gmax με πτώση
    main = phi < phi_min
    # S.465: G = 32 - 25 log10(phi) για phi_min <= phi < 48 μοίρες
    mid = (phi >= phi_min) & (phi < 48.0)
    far = phi >= 48.0

    g[main] = gmax
    g[mid] = 32.0 - 25*np.log10(phi[mid])
    g[far] = -10.0
    # Ασφάλεια: μην ξεπερνά το gmax
    return np.minimum(g, gmax)


def m2101_element_gain_db(theta_deg, phi_deg,
                          gain_max=5.0, theta_3db=65.0, phi_3db=65.0,
                          front_back=30.0, sla_v=30.0):
    """
    Διάγραμμα μεμονωμένου στοιχείου κατά ITU-R M.2101.
    theta_deg: γωνία από την κατακόρυφο (0=zenith), phi_deg: αζιμουθιακή.
    """
    theta = np.asarray(theta_deg, float)
    phi = np.asarray(phi_deg, float)
    # Κατακόρυφο πρότυπο
    a_v = -np.minimum(12*((theta - 90.0)/theta_3db)**2, sla_v)
    # Οριζόντιο πρότυπο
    a_h = -np.minimum(12*(phi/phi_3db)**2, front_back)
    a = -np.minimum(-(a_v + a_h), front_back)
    return gain_max + a


def m2101_array_gain_db(theta_deg, phi_deg, steer_theta_deg, steer_phi_deg,
                        n_rows=8, n_cols=8, element_gain_max=5.0,
                        f_ghz=3.6, d_spacing=0.5):
    """
    Σύνθετο κέρδος συστοιχίας AAS κατά ITU-R M.2101.
    Επιστρέφει το συνολικό κέρδος (dBi) προς κατεύθυνση (theta, phi)
    όταν η δέσμη είναι στραμμένη προς (steer_theta, steer_phi).
    d_spacing σε μήκη κύματος.
    """
    theta = np.radians(np.asarray(theta_deg, float))
    phi = np.radians(np.asarray(phi_deg, float))
    st = np.radians(steer_theta_deg)
    sp = np.radians(steer_phi_deg)

    # Στοιχειακό κέρδος
    ge = m2101_element_gain_db(theta_deg, phi_deg, gain_max=element_gain_max)

    # Array factor (M.2101 §5)
    # Θέσεις στοιχείων σε πλέγμα, βήμα d_spacing (σε λ)
    m = np.arange(n_rows)[:, None]
    n = np.arange(n_cols)[None, :]

    # Διαφορά φάσης ανά στοιχείο ως προς κατεύθυνση παρατήρησης
    # (χρησιμοποιούμε τυπική διατύπωση για ULA-2D)
    psi_v = 2*np.pi*d_spacing*(np.cos(theta) - np.cos(st))
    psi_h = 2*np.pi*d_spacing*(np.sin(theta)*np.sin(phi) - np.sin(st)*np.sin(sp))

    # Άθροισμα array factor (κανονικοποιημένο)
    # v_m,n = exp(j*(m*psi_v + n*psi_h)); |Σ w v|^2 / (NM) με ομοιόμορφο w
    real = np.cos(m*psi_v + n*psi_h).sum()
    imag = np.sin(m*psi_v + n*psi_h).sum()
    af_lin = (real**2 + imag**2) / (n_rows*n_cols)
    af_db = 10*np.log10(np.maximum(af_lin, 1e-12))

    return ge + af_db


# ----------------------------------------------------------------------------
# Γεωμετρία
# ----------------------------------------------------------------------------
def geometry_angles(bs_xy, bs_h, fss_xy, fss_h):
    """
    Υπολογίζει απόσταση 3D, και τις γωνίες (elevation προς BS από FSS).
    Επιστρέφει (distance_m, elev_from_fss_deg, azimuth_deg).
    """
    dx = bs_xy[0] - fss_xy[0]
    dy = bs_xy[1] - fss_xy[1]
    d_horiz = np.hypot(dx, dy)
    dz = bs_h - fss_h
    d3d = np.hypot(d_horiz, dz)
    elev = np.degrees(np.arctan2(dz, d_horiz))
    az = np.degrees(np.arctan2(dy, dx))
    return d3d, elev, az


def fss_off_axis_angle(elev_to_bs_deg, az_to_bs_deg,
                       fss_boresight_elev_deg, fss_boresight_az_deg):
    """
    Εκτός άξονα γωνία μεταξύ της κατεύθυνσης προς τον σταθμό βάσης και
    του κύριου άξονα (boresight) της κεραίας FSS (προς τον GEO δορυφόρο).
    Απλή σφαιρική προσέγγιση.
    """
    e1 = np.radians(elev_to_bs_deg); a1 = np.radians(az_to_bs_deg)
    e2 = np.radians(fss_boresight_elev_deg); a2 = np.radians(fss_boresight_az_deg)
    v1 = np.array([np.cos(e1)*np.cos(a1), np.cos(e1)*np.sin(a1), np.sin(e1)])
    v2 = np.array([np.cos(e2)*np.cos(a2), np.cos(e2)*np.sin(a2), np.sin(e2)])
    cosang = np.clip(np.dot(v1, v2), -1, 1)
    return np.degrees(np.arccos(cosang))


# ----------------------------------------------------------------------------
# Υπολογισμός παρεμβολής από έναν σταθμό βάσης (Κεφ. 7.5)
# ----------------------------------------------------------------------------
def single_bs_interference(distance_m, fss_off_axis_deg, p,
                           bs_steer_theta=96.0, bs_gain_toward_fss_db=None,
                           scenario="adjacent", aclr_db=45.0):
    """
    Υπολογισμός παρεμβολής ενός σταθμού βάσης προς τον επίγειο σταθμό FSS.

    scenario:
      - "co"       : συν-καναλική. Όλη η IMT πυκνότητα πέφτει εντός της ζώνης FSS.
      - "adjacent" : γειτονικών ζωνών. Στη ζώνη λήψης FSS φτάνει μόνο η OOB
                     συνιστώσα (μειωμένη κατά ACLR), αλλά η ΠΛΗΡΗΣ ισχύς φτάνει
                     στο ευρυζωνικό LNB -> ο κορεσμός γίνεται ο κυρίαρχος
                     περιορισμός (σύμφωνα με Lagunas 2020, Agarwal 2023).

    Επιστρέφει dict με i_dbw, i_over_n_db, p_in_lnb_dbm.
    """
    eirp_dbm_total = p.bs_tx_power_dbm
    if bs_gain_toward_fss_db is None:
        bs_gain_toward_fss_db = -3.0

    # Αγώγιμη ισχύς: αφαιρούμε το peak array gain από την EIRP κύριας δέσμης
    peak_array_gain = 10*np.log10(p.bs_array_rows*p.bs_array_cols) + p.bs_element_gain_dbi
    conducted_dbm = eirp_dbm_total - peak_array_gain
    eirp_toward_fss_dbm = conducted_dbm + bs_gain_toward_fss_db

    L = fspl_db(distance_m, p.f_ghz) + p.clutter_loss_db
    g_fss = fss_antenna_gain_dbi(fss_off_axis_deg, p.fss_ant_diameter_m, p.f_ghz, p.fss_ant_eff)

    # Ισχύς που φτάνει στην κεραία/LNB (πλήρες band, ό,τι εκπέμπει ο BS)
    p_rx_full_dbm = eirp_toward_fss_dbm - L + g_fss

    # --- Παρεμβολή ΕΝΤΟΣ της ζώνης λήψης FSS ---
    if scenario == "co":
        # Πλήρης ισχύς εντός της ζώνης FSS (κλάσμα εύρους bw_fss/bw_imt)
        overlap_frac_db = 10*np.log10(min(p.bw_fss_mhz, p.bw_imt_mhz)/p.bw_imt_mhz)
        i_dbm = p_rx_full_dbm + overlap_frac_db
    else:
        # adjacent: μόνο η OOB διαρροή (κατά ACLR) φτάνει στη ζώνη FSS
        i_dbm = p_rx_full_dbm - aclr_db

    i_dbw = i_dbm - 30.0
    n_dbw = thermal_noise_dbw(p.bw_fss_mhz*1e6, p.fss_noise_temp_k)
    i_over_n = i_dbw - n_dbw

    # --- Ισχύς στην είσοδο του ευρυζωνικού LNB (κρίσιμη για κορεσμό) ---
    # Ανεξαρτήτως σεναρίου, το ευρυζωνικό στάδιο αθροίζει ΟΛΗ την ισχύ.
    p_in_lnb_dbm = p_rx_full_dbm

    return {
        "i_dbw": float(i_dbw),
        "i_over_n_db": float(i_over_n),
        "p_in_lnb_dbm": float(p_in_lnb_dbm),
        "g_fss_dbi": float(g_fss),
        "fspl_db": float(L),
        "eirp_toward_fss_dbm": float(eirp_toward_fss_dbm),
    }


if __name__ == "__main__":
    p = Params()
    n = thermal_noise_dbw(p.bw_fss_mhz*1e6, p.fss_noise_temp_k)
    print(f"Θερμικός θόρυβος (36 MHz, 100K): {n:.1f} dBW")
    g0 = fss_antenna_gain_dbi(0.0, p.fss_ant_diameter_m, p.f_ghz)
    print(f"Μέγιστο κέρδος FSS (2.4m @3.6GHz): {float(g0):.1f} dBi")
    r = single_bs_interference(5000.0, 20.0, p)
    print("Single BS @5km, off-axis 20deg:", r)
