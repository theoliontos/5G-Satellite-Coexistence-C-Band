# 5G and Satellite Coexistence in the C-band

![Python](https://img.shields.io/badge/python-3.9%2B-blue)


A small Python tool that estimates **how far a 5G base station must be from a satellite receiving dish so that it does not
disturb it**, in the 3.4–3.8 GHz band, and **how much different countermeasures help**.

It accompanies a diploma thesis at the National Technical University of Athens (NTUA).

<p align="center">
  <img src="figures/fig_8_7_heatmap.png" width="640" alt="Map of safe distances and elevation angles">
  <br><sub>Green = safe, red = interference too high. The dashed line is the limit (I/N = −10 dB).</sub>
</p>

## Academic Context

This project is based on my diploma thesis at the
National Technical University of Athens (NTUA),
School of Electrical and Computer Engineering.

**Thesis title:** Mobile and Satellite Services of
the Next Generation: Spectrum Coordination,
Interference Analysis and Mitigation Techniques.

The project implements Python-based simulations
to investigate 5G–satellite coexistence in the C-band.

## The problem in plain words

Satellite dishes in the C-band listen to very weak signals around 3.4–4.2 GHz. 5G networks now use 3.4–3.8 GHz as well.
A 5G base station near a dish can disturb it in two ways:

1. **Added noise:** part of the 5G signal falls inside the channel the dish is listening to and raises its noise level.
2. **Overload:** the strong 5G signal, even outside that channel, can overload the dish's first amplifier (the LNB) so that
   it stops amplifying the weak satellite signal properly.

This tool calculates both effects and reports the minimum distance at which the dish is protected.

## Terms used

| Term | Meaning |
|---|---|
| **FSS** | Fixed-satellite service: the satellite link received by the dish |
| **LNB** | The dish's first, wideband low-noise amplifier (about 3.4–4.2 GHz) |
| **I/N** | Interference-to-noise ratio. The protection criterion is **I/N ≤ −10 dB** |
| **LNB saturation** | Overload of the LNB. Modelled as a limit of **−60 dBm** at its input |
| **ACLR** | How much 5G power leaks outside its own channel (45 dB here) |
| **Co-channel / adjacent band** | 5G on the same frequency as the dish / on a neighbouring one |
| **Off-axis angle** | Angle between the dish's pointing direction and the direction of the base station |
| **Beamforming, downtilt** | Ways of pointing the 5G beam away from the dish |
| **Clutter** | Extra signal loss caused by buildings and trees near the dish |

## Main findings

These are results of the model in the reference scenario below, not field measurements.

- **Same channel (co-channel):** the criterion is not met anywhere within 60 km.
- **Adjacent band:** when the base station radiates weakly toward the dish (side-lobe case: gain −3 dB, dish 20° off-axis) the dish is protected beyond about
  **6.4 km**.
- **Worst case, no countermeasures:** about **22.6 km**.
- **Countermeasures work, especially combined:** filtering, beamforming, downtilt and clutter each reduce the distance, and
  together they reduce it to 0.2 km or less (see the table below).
- **In this model the noise criterion (I/N) is stricter than the overload criterion.** With an ACLR of 45 dB, I/N ≤ −10 dB
  corresponds to a received power of −68 dBm, which is 8 dB below the −60 dBm overload threshold. The overload
  criterion would become the stricter one only for an ACLR above about 53 dB.
- **Many base stations add up:** with 3 or more stations within 10 km the average interference already exceeds the criterion, and the 80th percentile exceeds it even with a single station.

### Minimum protection distance per strategy

Adjacent band, dish at 15° off-axis, both criteria must be met.

| Strategy | Gain of the base station toward the dish | Minimum distance |
|---|---|---|
| No mitigation (worst case) | +5 dB | 22.55 km |
| Beamforming | −8 dB | 5.01 km |
| Downtilt + null | −15 dB | 2.28 km |
| 30 dB filter in front of the LNB | +5 dB | 0.71 km |
| 20 dB clutter loss | +5 dB | 2.28 km |
| All of the above combined | −15 dB (+ 20 dB clutter, 30 dB filter) | ≤ 0.2 km |

Two details matter when reading this table:

- The gains (+5, −8, −15 dB) are **absolute values**, not reductions. Compared with the +5 dB case, beamforming reduces the
  signal by 13 dB and downtilt + null by 20 dB.
- The distance search starts at 0.2 km. For the combined case the criteria are already met there, so **0.2 km is a lower
  limit, not an exact result**; the true value is smaller.

### Aggregate interference from many base stations

Base stations placed randomly within 10 km of the dish, adjacent band, 1500 random trials. The protection criterion refers to
the **80th percentile**, i.e. the value exceeded 20 % of the time.

| Base stations | Mean I/N (dB) | 80th percentile (dB) | 95th percentile (dB) |
|---|---|---|---|
| 1 | −13.7 | −6.0 | 2.4 |
| 3 | −4.9 | 1.1 | 6.5 |
| 5 | −1.1 | 3.7 | 9.0 |
| 10 | 3.2 | 6.9 | 11.5 |
| 20 | 7.3 | 10.5 | 14.9 |
| 50 | 12.1 | 14.2 | 17.6 |

## Figures

<table>
<tr>
<td><img src="figures/fig_8_1_in_distance.png" alt="I/N versus distance"><br><sub>I/N falls with distance; co-channel never reaches the limit.</sub></td>
<td><img src="figures/fig_8_2_lnb_saturation.png" alt="LNB input power"><br><sub>Power at the LNB input compared with the overload threshold.</sub></td>
</tr>
<tr>
<td><img src="figures/fig_8_3_offaxis.png" alt="Off-axis angle"><br><sub>The dish rejects signals coming from directions away from its axis.</sub></td>
<td><img src="figures/fig_8_4_aggregate.png" alt="Aggregate interference"><br><sub>Interference grows with the number of base stations.</sub></td>
</tr>
<tr>
<td><img src="figures/fig_8_5_guardband.png" alt="Guard band and filter"><br><sub>A filter and a frequency gap between 5G and the dish reduce interference.</sub></td>
<td><img src="figures/fig_8_6_strategies.png" alt="Mitigation strategies"><br><sub>Minimum protection distance for each countermeasure.</sub></td>
</tr>
</table>

## How the model works

```text
conducted power = EIRP of the main beam − peak array gain            (≈ 54.9 dBm)
power at LNB    = conducted power + base-station gain toward dish
                  − path loss + dish gain at the off-axis angle
interference    = power at LNB − ACLR                                 (adjacent band)
                = power at LNB + 10·log10(36/100)                     (co-channel)
noise           = k · T · B = −133.0 dBW                              (T = 100 K, B = 36 MHz)

dish is protected if   I/N ≤ −10 dB   and   power at LNB ≤ −60 dBm
```

Path loss is free-space loss plus an optional constant clutter loss. The dish gain follows the ITU-R S.465 pattern.

### Reference scenario

| Parameter | Value |
|---|---|
| Frequency | 3.6 GHz (5G band n78); 5G channel 100 MHz, satellite channel 36 MHz |
| Base station | macro, 8×8 antenna array, EIRP 78 dBm, height 25 m |
| Dish | 2.4 m diameter, noise temperature 100 K, height 3 m |
| Dish elevation | 15° (worst case) |
| ACLR (adjacent band) | 45 dB |
| LNB overload threshold | −60 dBm (taken from the literature, Lagunas et al., 2020) |
| Protection criterion | I/N ≤ −10 dB for 20 % of the time (ITU-R SF.1486, S.1432) |

## Quick Start

Clone the repository and install the required dependencies:

    git clone https://github.com/theoliontos/5G-Satellite-Coexistence-C-Band.git
    cd 5G-Satellite-Coexistence-C-Band
    pip install -r requirements.txt

Run the simulation:

    python run_scenarios.py

The simulation generates numerical results in `results.json` and visualization figures.



## Repository Layout

    5G-Satellite-Coexistence-C-Band/
    ├── README.md
    ├── .gitignore
    ├── requirements.txt
    ├── coexistence.py
    ├── run_scenarios.py
    ├── results.json
    └── figures/
        ├── fig_8_1_in_distance.png
        ├── fig_8_2_lnb_saturation.png
        ├── fig_8_3_offaxis.png
        ├── fig_8_4_aggregate.png
        ├── fig_8_5_guardband.png
        ├── fig_8_6_strategies.png
        └── fig_8_7_heatmap.png

```

## Assumptions and limitations

- Path loss is free-space plus an optional constant clutter value. There is no terrain and no full ITU-R P.452 model.
- The gain of the base station toward the dish is a **chosen input** (−3, −8, −15 or +5 dB), not calculated from the antenna
  array pattern. The ITU-R M.2101 functions in `coexistence.py` are not used for the results. The +5 dB case corresponds to
  about 59.9 dBm EIRP toward the dish, not the full main-beam EIRP of 78 dBm.
- In the many-stations scenario, positions, gains and off-axis angles are random, so it is not a "no mitigation" case.
- Distances are grid points between 0.2 and 60 km, so values at the ends are limits.
- Results are model estimates. They have not been validated with field measurements, and the −60 dBm overload threshold is an
  assumption from the literature.
- The Monte Carlo part uses a fixed random seed (42) and 1500 trials per station count. Small differences can appear
  between NumPy versions.

