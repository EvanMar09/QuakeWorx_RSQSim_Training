#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compares RSQSim to UCERF3 by FAULT PARTICIPATION for M >= 6.7 events,
using TIME-INDEPENDENT (TI, Poisson) probabilities only.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

# --- Configuration ---
indirs = [
    "/Users/emarschall/Desktop/RSQSim_stuff/Bay_Area/New_RC_runs/Connected_run_uniform3/",
    "/Users/emarschall/Desktop/RSQSim_stuff/Bay_Area/New_RC_runs/Disconnected_run_uniform3/",
]

outdir = "/Users/emarschall/Desktop/RSQSim_stuff/AGU_Poster/"

filenames = [
    "connected_uni",
    "disconnected_uni",
]

fault_files = [
    "East_Bay_Updated_Connected_HSR3.flt",
    "East_Bay_Updated_Disconnected_HSR3.flt",
]
e_files = [f + ".eList" for f in filenames]
p_files = [f + ".pList" for f in filenames]
d_files = [f + ".dList" for f in filenames]  # per-patch slip, same order/format as eList/pList

Model_Type = "Uniform"
Model_names = ["Connected", "Disconnected"]

try:
    os.makedirs(outdir, exist_ok=True)
    print(f"Folder '{outdir}' exists.")
except OSError as e:
    print(f"Error creating folder: {e}")

M_threshold = 6.7
time_frame = 30
beginning_string = "%%% end input files"
col_names = ["t", "Mo", "Mw", "nuc_x", "nuc_y", "nuc_z", "area", "duration", "nuc_element"]

# --- Fault participation requires enough rupture on that fault to reach
# a minimum cumulative moment, rather than counting any single patch that
# ruptures. Per-patch moment is Mo_patch = mu * patch_area * slip (dList),
# summed over all patches on that fault within the event; the fault
# "participates" only if that sum reaches the Mw threshold below.
PATCH_SIDE_LENGTH_M = 500.0  # equilateral triangle side length
PATCH_AREA_M2 = (np.sqrt(3) / 4.0) * PATCH_SIDE_LENGTH_M ** 2
SHEAR_MODULUS_PA = 30e9  # mu
FAULT_PARTICIPATION_MW_THRESHOLD = 6.0
# Hanks & Kanamori (SI): Mw = (2/3) * (log10(Mo) - 9.1), Mo in N*m
fault_participation_mo_threshold = 10 ** (1.5 * FAULT_PARTICIPATION_MW_THRESHOLD + 9.1)

results = {}            # per-model TI participation probabilities, by fault
participation_pct = {}
fault_strings = None

# --- Process Both Models ---
for m_idx, model_name in enumerate(Model_names):
    print(f"Processing model: {model_name}...")

    indir = indirs[m_idx]
    infile = "eqs." + filenames[m_idx] + ".out"
    filepath = indir + infile
    fault_filepath = indir + fault_files[m_idx]

    # Locate data start
    starting_index = []
    with open(filepath, 'r') as f:
        for line_num, line in enumerate(f, 0):
            if beginning_string in line:
                starting_index.append(line_num)
                break

    # Load events
    df_events = pd.read_csv(filepath, sep=" ", header=None, skiprows=starting_index[0] + 1, names=col_names)
    df_events.t = df_events.t / (60 * 60 * 24 * 365.25)

    time_skip = 1 if "Creeping" in Model_Type else 5000
    max_time = int(np.floor(np.max(df_events.t.values)))
    usable_duration = max_time - time_skip

    data_events = np.fromfile(indir + e_files[m_idx], dtype=np.int32)
    data_patches = np.fromfile(indir + p_files[m_idx], dtype=np.int32)
    data_slips = np.fromfile(indir + d_files[m_idx], dtype='<f8')

    # Load fault file
    fault = pd.read_csv(fault_filepath, sep=" ", header=None)
    if fault_strings is None:
        fault_strings = ["Hay", "Cal", "Napa", "Rodgers", "Frank"]
        found = set(np.unique(fault[12]))
        missing = set(fault_strings) - found
        extra = found - set(fault_strings)
        if missing:
            raise ValueError(f"fault_strings expects {missing} but they're not in {fault_filepath}")
        if extra:
            print(f"[WARN] {fault_filepath} has fault names not in fault_strings: {extra} -- they'll be ignored")
    seg_names = fault[12].values

    # Qualifying events
    valid_events_df = df_events[(df_events.Mw >= M_threshold) & (df_events.t >= time_skip) & (df_events.t < max_time)]
    valid_event_ids = valid_events_df.index.values + 1

    participation_event_count = {name: 0 for name in fault_strings}

    for event in valid_event_ids:
        event_indices = np.flatnonzero(np.isin(data_events, event))
        patches = data_patches[event_indices]
        slips = data_slips[event_indices]
        patch_moments = SHEAR_MODULUS_PA * PATCH_AREA_M2 * slips
        patch_fault_names = seg_names[patches - 1]

        # Cumulative moment released on each fault by this event (summed
        # across every patch on that fault that ruptured, not just a count).
        event_fault_moment = pd.Series(patch_moments).groupby(patch_fault_names).sum()

        for name, fault_moment in event_fault_moment.items():
            if name in participation_event_count and fault_moment >= fault_participation_mo_threshold:
                participation_event_count[name] += 1

    total_qualifying_events = len(valid_event_ids)
    participation_pct[model_name] = {
        name: (100 * participation_event_count[name] / total_qualifying_events if total_qualifying_events else 0.0)
        for name in fault_strings
    }

    # ---- PARTICIPATION: time-independent (Poisson) probability ----
    model_time_indep_probs = []
    for name in fault_strings:
        rate = participation_event_count[name] / usable_duration if usable_duration > 0 else 0.0
        model_time_indep_probs.append((1 - np.exp(-rate * time_frame)) * 100)

    results[model_name] = model_time_indep_probs

    print(f"  {total_qualifying_events} qualifying M>={M_threshold} events; "
          f"participation %: " +
          ", ".join(f"{n}={participation_pct[model_name][n]:.1f}%" for n in fault_strings))

#%% --- UCERF3 Probabilities ---
# 30-yr M >= 6.7 time-independent (Poisson) probabilities for each fault,
# in percent, as (mean, min, max). All values are assigned directly.
#
# Hayward and Calaveras: the mean values (22 and 18) are based on the
# time-independent values presented in Field, et al. (2015),
#(Figure 7). 

#The min and max
# bounds (9-36 and 8-36) are based on the supplementary material of Field, et al. (2014)
#
# Napa, Rodgers and Frank: each is a single UCERF3 fault section, so the
# probability is 1 - exp(-rate * 30 yr) of the UCERF3 annual participation
# rate (M >= 6.7, mean / min / max):
#   West Napa      6.631257E-4 / 2.275297E-4 / 2.566178E-3 per yr
#   Rodgers Creek  3.2336744E-3 / 2.2245434E-3 / 4.1210074E-3 per yr
#   Franklin       5.71326E-4 / 5.254246E-6 / 3.8302576E-3 per yr
UCERF3_FAULT_PROBS = {          # percent: (mean, min, max)
    "Hay":     (22.0, 9.0, 36.0),
    "Cal":     (18.0, 8.0, 36.0),
    "Napa":    (1.97, 0.68, 7.41),
    "Rodgers": (9.25, 6.46, 11.63),
    "Frank":   (1.7, 0.02, 10.86),
}
ucerf_probs_mean = [UCERF3_FAULT_PROBS[n][0] for n in fault_strings]
ucerf_probs_min = [UCERF3_FAULT_PROBS[n][1] for n in fault_strings]
ucerf_probs_max = [UCERF3_FAULT_PROBS[n][2] for n in fault_strings]

# Create Error arrays for matplotlib
ucerf_mean_arr = np.array(ucerf_probs_mean)
ucerf_yerr = np.vstack([
    ucerf_mean_arr - np.array(ucerf_probs_min),
    np.array(ucerf_probs_max) - ucerf_mean_arr,
])


# Helper function for drawing labels over bars (rotated so they don't collide).
# `lift` raises the label, e.g. above an error-bar whisker.
def add_labels(ax, rects, label_fs, lift=None):
    for k, rect in enumerate(rects):
        height = rect.get_height()
        if pd.isna(height) or height < 0:
            height = 0.0
        y_anchor = height + (lift[k] if lift is not None else 0.0)
        x_anchor = rect.get_x() + (rect.get_width() / 2)
        ax.annotate(f'{height:.1f}%',
                    xy=(x_anchor, y_anchor),
                    xytext=(0, 2), textcoords="offset points",
                    ha='center', va='bottom', fontsize=label_fs, fontweight='semibold', rotation=90)


#%% --- FIGURE: Participation (time-independent only) ---
# Font sizes (pt). Raise these if the figure is placed smaller than its saved width.
FS_AXIS = 10     # axis labels
FS_TICK = 9      # tick labels (fault names, y values)
FS_BARLABEL = 8  # percentage labels above the bars
FS_LEGEND = 8.5  # legend

# Same fault order and full names as in the text
display_order = ["Hay", "Cal", "Rodgers", "Napa", "Frank"]
full_names = {"Hay": "Hayward", "Cal": "Calaveras", "Rodgers": "Rodgers Creek",
              "Napa": "West Napa", "Frank": "Franklin"}
order_idx = [fault_strings.index(n) for n in display_order]


def reorder(values):
    return [values[i] for i in order_idx]


plot_labels = [full_names[n] for n in display_order]
ucerf_plot_mean = reorder(ucerf_probs_mean)
ucerf_plot_err = ucerf_yerr[:, order_idx]
conn_plot = reorder(results['Connected'])
disconn_plot = reorder(results['Disconnected'])

x = np.arange(len(display_order))
width = 0.25
offsets = [-1, 0, 1]

fig, ax = plt.subplots(figsize=(6, 3))

r1 = ax.bar(x + offsets[0] * width, ucerf_plot_mean, width, label='UCERF3',
            color='lightgreen', edgecolor='black', linewidth=0.5)
ax.errorbar(x + offsets[0] * width, ucerf_plot_mean, yerr=ucerf_plot_err, fmt='none',
            ecolor='darkgreen', elinewidth=1.2, capsize=2, capthick=1.2)

r2 = ax.bar(x + offsets[1] * width, conn_plot, width, label='Connected (TI)',
            color='darkblue', edgecolor='black', alpha=0.9, linewidth=0.5)
r3 = ax.bar(x + offsets[2] * width, disconn_plot, width, label='Disconnected (TI)',
            color='darkblue', edgecolor='black', hatch='//', alpha=0.9, linewidth=0.5)

# No plot title: the panel label and caption carry that information
ax.set_ylabel(f'{time_frame} Year Probability (%)', fontsize=FS_AXIS, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(plot_labels, rotation=20, ha='right', fontsize=FS_TICK)
ax.tick_params(axis='both', labelsize=FS_TICK)
ax.grid(axis='y', linestyle='--', alpha=0.4, linewidth=0.5)
ax.set_ylim(0, 70)  # You may need to adjust this ylim based on your data

# Draw the full box (top and right edges too) and leave a little room on each side
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(0.8)
    spine.set_color('black')
ax.margins(x=0.02)

ax.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, -0.32),
    fontsize=FS_LEGEND,
    ncol=3,
    frameon=True,
    framealpha=0.9,
    handletextpad=0.4,
    columnspacing=1.0,
)

add_labels(ax, r1, FS_BARLABEL, lift=ucerf_plot_err[1])  # above the UCERF3 whisker
add_labels(ax, r2, FS_BARLABEL)
add_labels(ax, r3, FS_BARLABEL)

plt.tight_layout()
plt.savefig(outdir + f'participation_Comparison_Models_{time_frame}yr_M{M_threshold}_{Model_Type}_TI.png',
            dpi=300, bbox_inches='tight', pad_inches=0.15)

# --- Is each model inside the UCERF3 min-max range? (for the text) ---
print("\nModel participation vs. UCERF3 range (30-yr probability, %):")
ucerf_lo = [np.array(ucerf_probs_min)[i] for i in order_idx]
ucerf_hi = [np.array(ucerf_probs_max)[i] for i in order_idx]
for i, label in enumerate(plot_labels):
    for model_name, vals in (("Connected", conn_plot), ("Disconnected", disconn_plot)):
        inside = ucerf_lo[i] <= vals[i] <= ucerf_hi[i]
        print(f"  {label:<14}{model_name:<13}{vals[i]:6.1f}   UCERF3 range "
              f"{ucerf_lo[i]:5.1f}-{ucerf_hi[i]:5.1f}   {'inside' if inside else 'OUTSIDE'}")

plt.show()
