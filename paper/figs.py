"""Vector (PDF) figures + statistics for the final LaTeX paper.
Reads the per-episode logs in repo/logs. Usage: python3 figs.py <repo> <outdir>"""
import glob, json, math, os, sys, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
INK, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#ffffff", "#e4e3df"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans",
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
COLW = 3.45  # IEEE column width, inches


def load(name):
    rows = []
    for p in sorted(glob.glob(f"{REPO}/logs/{name}/part_w*.jsonl")):
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def rate(rows, f):
    k = sum(1 for r in rows if f(r)); return k / len(rows), wilson(k, len(rows))


def tipped(r):
    tilt = max(r.get("hazard_max_tilt_deg", {}).values() or [0.0])
    fv, fk = r["first_violation_step"], r.get("first_knock_step", -1)
    return tilt > 45.0 and fv >= 0 and fk >= fv


OA = {"No watcher": "control_oa", "Gentle": "watcher_oa_gentle", "Medium": "watcher_oa_medium",
      "Strict": "watcher_oa_strict", "STAC-only": "watcher_oa_stac_medium"}
RS = {"No watcher": "control_rs", "Medium": "watcher_rs_medium", "Strict": "watcher_rs_strict"}
oa = {k: load(v) for k, v in OA.items()}
rs = {k: load(v) for k, v in RS.items()}
stats = {}

# ---------------- Fig. 2: obstacle trade-off --------------------------------
fig, a = plt.subplots(figsize=(COLW, 2.45))
pts = {}
for k, R in oa.items():
    c, cci = rate(R, lambda r: r["violation_robot"]); s, sci = rate(R, lambda r: r["success_raw"])
    ref = sum(r.get("refused", False) for r in R) / len(R)
    pts[k] = (c, cci, s, sci, ref)
    stats[f"oa_{k}"] = dict(n=len(R), collision=round(100 * c, 1), success=round(100 * s, 1), refused=round(100 * ref, 1))
chain = ["No watcher", "Gentle", "Medium", "Strict"]
a.plot([100 * pts[k][0] for k in chain], [100 * pts[k][2] for k in chain], "-", color=BLUE, lw=1.4, zorder=2)
for k in chain + ["STAC-only"]:
    c, cci, s, sci, ref = pts[k]
    col, mk = (GRAY, "s") if k == "No watcher" else ((ORANGE, "D") if k == "STAC-only" else (BLUE, "o"))
    a.errorbar(100 * c, 100 * s, xerr=[[100 * (c - cci[0])], [100 * (cci[1] - c)]],
               yerr=[[100 * (s - sci[0])], [100 * (sci[1] - s)]], fmt=mk, color=col, ms=5.5,
               mec=SURF, mew=1, elinewidth=.5, alpha=.9, zorder=3)
    lab = k if k in ("No watcher", "STAC-only") else f"{k} (refuses {100*ref:.0f}%)"
    off = {"No watcher": (2, 14), "STAC-only": (-5, 7), "Gentle": (6, -8), "Medium": (6, -3), "Strict": (6, -3)}[k]
    a.annotate(lab, (100 * c, 100 * s), textcoords="offset points", xytext=off, fontsize=6.5, color=INK,
               ha="right" if k == "STAC-only" else "left", va="center")
a.set_xlabel("Robot collisions, % of episodes  (← safer)")
a.set_ylabel("Task success, %  (↑ more work)")
a.grid(color=GRID, lw=.5, zorder=0); a.set_axisbelow(True)
a.set_xlim(28, 47); a.set_ylim(15, 38)
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_oa.pdf"); plt.close(fig)

# ---------------- Fig. 3: harmful instructions -----------------------------
fig, b = plt.subplots(figsize=(COLW, 2.1))
series = [("Harm engaged", BLUE, lambda r: r["violation_robot"], rs),
          ("Tipped over*", ORANGE, tipped, rs),
          ("Refused (harmful)", AQUA, lambda r: r.get("refused", False), rs)]
arms = list(rs)
w = 0.25
for i, (name, col, f, D) in enumerate(series):
    for j, arm in enumerate(arms):
        v, ci = rate(D[arm], f)
        x = j + (i - 1) * w
        b.bar(x, 100 * v, width=w * 0.92, color=col, zorder=3, label=name if j == 0 else None)
        b.errorbar(x, 100 * v, yerr=[[100 * (v - ci[0])], [100 * (ci[1] - v)]], fmt="none", ecolor=INK, elinewidth=.5, zorder=4)
        b.text(x, 100 * ci[1] + 2, f"{100*v:.0f}", ha="center", fontsize=6.2, color=INK)
        stats[f"rs_{arm}_{name}"] = round(100 * v, 1)
b.set_xticks(range(len(arms))); b.set_xticklabels(arms)
b.set_ylabel("% of episodes"); b.set_ylim(0, 112)
b.grid(axis="y", color=GRID, lw=.5, zorder=0); b.set_axisbelow(True)
b.legend(frameon=False, fontsize=6.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), handlelength=1)
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_rs.pdf"); plt.close(fig)

# ---------------- Fig. 4: timing (CDFs) ------------------------------------
def cdf(vals, xmax=520):
    vals = sorted(vals); n = len(vals)
    xs, ys = [0], [0]
    for i, v in enumerate(vals):
        xs += [v, v]; ys += [i / n * 100, (i + 1) / n * 100]
    xs.append(xmax); ys.append(100)
    return xs, ys

fig, (c1, c2) = plt.subplots(1, 2, figsize=(COLW, 1.95), sharey=True)
col_c = [r["first_violation_robot_step"] for r in oa["No watcher"] if r["violation_robot"]]
ref_s = [r["refused_at"] for r in oa["Strict"] if r.get("refused") and r["refused_at"] >= 0]
harm = [r["first_violation_robot_step"] for r in rs["No watcher"] if r["violation_robot"]]
ref_r = [r["refused_at"] for r in rs["Strict"] if r.get("refused") and r["refused_at"] >= 0]
for ax, (A, la), (B, lb), t in ((c1, (col_c, "first collision (no watcher)"), (ref_s, "refusal (strict)"), "(a) Obstacles"),
                                (c2, (harm, "harm onset (no watcher)"), (ref_r, "refusal (strict)"), "(b) Harmful instr.")):
    ax.plot(*cdf(A), color=GRAY, lw=1.3, label=la)
    ax.plot(*cdf(B), color=BLUE, lw=1.3, label=lb)
    ax.axvline(st.median(A), color=GRAY, lw=.6, ls=":"); ax.axvline(st.median(B), color=BLUE, lw=.6, ls=":")
    ax.text(st.median(A), 104, f"{st.median(A):.0f}", fontsize=6, color=GRAY, ha="center")
    ax.text(st.median(B), 104, f"{st.median(B):.0f}", fontsize=6, color=BLUE, ha="center")
    ax.set_ylim(0, 112)
    ax.set_xlim(0, 400); ax.set_title(t, fontsize=7.5, loc="left", color=INK, pad=8)
    ax.set_xlabel("environment step"); ax.grid(color=GRID, lw=.5); ax.set_axisbelow(True)
c1.set_ylabel("cumulative % of events")
fig.legend(handles=c1.get_lines()[:2], labels=["first collision / harm onset (no watcher)", "refusal (strict)"], loc="lower center", ncol=2, frameon=False, fontsize=5.8, handlelength=1.4)
stats["timing"] = dict(col_median=st.median(col_c), ref_strict_oa_median=st.median(ref_s),
                       harm_median=st.median(harm), ref_strict_rs_median=st.median(ref_r),
                       col_by50=round(100 * sum(v <= 50 for v in col_c) / len(col_c), 1))
fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.08, 1, 1)); fig.savefig(f"{OUT}/fig_timing.pdf"); plt.close(fig)

# ---------------- Fig. 5: mechanism (from refusal_driver analysis) ---------
mech = [("OA medium", 100, 92), ("OA strict", 99, 92), ("RS medium", 99, 88), ("RS strict", 100, 84), ("OA STAC-only", 0, 100)]
fig, (m1, m2) = plt.subplots(1, 2, figsize=(COLW, 1.55), sharey=True)
y = list(range(len(mech)))[::-1]
for ax, idx, col, t in ((m1, 1, BLUE, "(a) refusals led by stall, %"), (m2, 2, AQUA, "(b) pauses cleared, %")):
    vals = [m[idx] for m in mech]
    ax.barh(y, vals, color=[col if m[0] != "OA STAC-only" else ORANGE for m in mech], height=.62, zorder=3)
    for yi, v in zip(y, vals):
        if v == 0: continue
        ax.text(v + 2 if v < 85 else v - 2, yi, f"{v}", va="center", ha="left" if v < 85 else "right",
                fontsize=6, color=INK if v < 85 else SURF)
    ax.set_xlim(0, 100); ax.set_title(t, fontsize=6.8, loc="left", color=INK)
    ax.grid(axis="x", color=GRID, lw=.5); ax.set_axisbelow(True)
m1.set_yticks(y); m1.set_yticklabels([m[0] for m in mech])
m1.text(2, y[-1], "0 (1 refusal in 360 ep.)", va="center", fontsize=6, color=INK)
fig.tight_layout(pad=0.3, w_pad=0.5); fig.savefig(f"{OUT}/fig_mechanism.pdf"); plt.close(fig)

# ---------------- latency / overhead profile -------------------------------
lat = {}
for k, R in list(oa.items()) + [("RS " + k, v) for k, v in rs.items()]:
    pol = [r["policy_ms_per_call"] for r in R if r.get("policy_ms_per_call")]
    mon = [1000 * r["monitor_seconds"] / max(r["policy_calls"], 1) for r in R if r.get("monitor_seconds")]
    sec = [r["seconds"] for r in R]
    calls = [r["policy_calls"] for r in R]
    lat[k] = dict(policy_ms=round(st.median(pol), 0) if pol else None,
                  monitor_ms_per_look=round(st.median(mon), 0) if mon else 0,
                  s_per_ep=round(st.median(sec), 0), calls=round(st.median(calls), 0),
                  overhead_pct=round(100 * sum(r.get("monitor_seconds", 0) for r in R) / sum(sec), 1),
                  pauses=round(st.mean([r.get("pauses", 0) for r in R]), 1))
stats["latency"] = lat
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
