"""Generate report figures from the derived snapshots."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "derived"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.edgecolor"] = "#d9dee5"
plt.rcParams["axes.linewidth"] = 0.8

C = ["#1f3a5f", "#2f6f5e", "#a8842c", "#a9573b", "#5b4b8a", "#4d7d99", "#777777"]


def style(ax):
    ax.grid(axis="y", color="#eef1f4", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)


def main():
    # 1 strategy nav
    nav = pd.read_csv(D / "strategy_nav.csv", parse_dates=["date"]).set_index("date")
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for i, c in enumerate(nav.columns):
        ax.plot(nav.index, nav[c], label=c, color=C[i % len(C)],
                linewidth=2.2 if c == "Blockpig组合" else 1.2)
    ax.set_ylabel("累计净值")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    style(ax)
    save(fig, "strategy_nav")

    # 2 factor returns
    fr = pd.read_csv(D / "factor_model_returns.csv", parse_dates=["date"]).set_index("date")
    cols = ["MKT", "SMB", "HML", "RMW", "CMA", "PMO"]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for i, c in enumerate(cols):
        ax.plot(fr.index, (1 + fr[c].fillna(0)).cumprod(), label=c, color=C[i], linewidth=1.5)
    ax.set_ylabel("累计净值")
    ax.legend(frameon=False, fontsize=8, ncol=6, loc="upper left")
    style(ax)
    save(fig, "factor_nav")

    # 3 sector rotation
    rot = pd.read_csv(D / "sector_rotation_returns.csv", parse_dates=["date"]).set_index("date")
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.plot(rot.index, rot["nav"], label="动量轮动", color=C[0], linewidth=2)
    ax.plot(rot.index, rot["nav_bench"], label="行业等权", color="#8a8f98", linewidth=1.2,
            linestyle="--")
    ax.set_ylabel("累计净值")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax)
    save(fig, "sector_nav")

    # 4 quantile portfolios
    q = pd.read_csv(D / "factor_quantiles.csv", parse_dates=["date"]).set_index("date")
    qnav = (1 + q).cumprod()
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    for i, c in enumerate(qnav.columns):
        ax.plot(qnav.index, qnav[c], label=c, color=C[i], linewidth=2 if c in ("Q1", "Q5") else 1.0)
    ax.set_ylabel("累计净值")
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper left")
    style(ax)
    save(fig, "quantiles")

    # 5 valuation forward
    vf = pd.read_csv(D / "valuation_forward.csv")
    vf["label"] = [f"{a*100:.0f}-{b*100:.0f}%" for a, b in zip(vf["估值分位下限"], vf["估值分位上限"])]
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    ax.bar(vf["label"], vf["未来收益中位数"] * 100,
           color=["#2f6f5e" if v > 0 else "#a9573b" for v in vf["未来收益中位数"]])
    ax.set_ylabel("未来 12 个月中位收益 %")
    ax2 = ax.twinx()
    ax2.plot(vf["label"], vf["正收益概率"] * 100, color="#a8842c", marker="o", linewidth=1.5)
    ax2.set_ylabel("正收益概率 %")
    ax2.set_ylim(0, 100)
    style(ax)
    save(fig, "valuation_forward")

    # 6 temperature components
    import json
    temp = json.loads((D / "market_temp.json").read_text(encoding="utf-8"))
    parts = pd.Series(temp.get("parts", {})).dropna()
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.barh(parts.index, parts.values, color=["#2f6f5e" if v >= 50 else "#a9573b" for v in parts.values])
    ax.axvline(50, color="#8a8f98", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("得分")
    style(ax)
    save(fig, "temperature")

    # 7 asset correlation
    corr = pd.read_csv(D / "asset_correlation.csv").set_index("资产")
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, fontsize=9)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=9)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "correlation")

    # 8 regime
    reg = pd.read_csv(D / "regime_performance.csv").set_index("regime")
    cols = [c for c in reg.columns if c != "月数"]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    im = ax.imshow(reg[cols].values * 100, cmap="RdYlGn", vmin=-30, vmax=40, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, fontsize=9)
    ax.set_yticks(range(len(reg)), reg.index, fontsize=9)
    for i in range(len(reg)):
        for j in range(len(cols)):
            ax.text(j, i, f"{reg.values[i,j]*100:.0f}%", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8, label="年化收益 %")
    save(fig, "regime")

    # 9 signal scores
    sig = pd.read_csv(D / "signals.csv").sort_values("score")
    pick = pd.concat([sig.head(7), sig.tail(7)])
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.barh(pick["name"], pick["score"],
            color=["#a9573b" if v < 40 else ("#2f6f5e" if v > 55 else "#8a8f98") for v in pick["score"]])
    ax.set_xlabel("综合评分")
    ax.set_xlim(0, 100)
    style(ax)
    save(fig, "signals")

    print("figures saved to", OUT)


if __name__ == "__main__":
    main()
