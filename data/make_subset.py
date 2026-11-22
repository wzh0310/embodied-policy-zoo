# -*- coding: utf-8 -*-
"""生成样本效率实验用的离线数据子集。

从全量数据集（expert 50 / medium 100 / random 50 条）按指定规模抽取：
策略为"每条质量组轮转均匀抽取"，保证子集覆盖所有质量等级，与全量分布一致。

用法::

    python data/make_subset.py --sizes 10 30 100
    # 生成 data/subsets/sub10.hdf5 / sub30.hdf5 / sub100.hdf5
    # 训练时: python algos/iql/train_iql.py --data data/subsets/sub30.hdf5

子集结构与会 hdf5 完全一致（每 quality 组: actions/dones/episode_lengths/
images/rewards/states），data.offline_dataset 可直接加载。
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from data.offline_dataset import HDF5  # noqa: E402

QUALITY_ORDER = ["expert", "medium", "random"]
FULL_N = {"expert": 50, "medium": 100, "random": 50}


def take_subset(n_total: int):
    """把 n_total 条回合按质量比例（50:100:50 = 1:2:1）分配到各质量组。

    返回 dict quality -> n_episodes（不超过该组全量）。
    """
    weights = np.array([FULL_N[q] for q in QUALITY_ORDER], dtype=float)
    alloc = np.floor(weights / weights.sum() * n_total).astype(int)
    # 余数按权重从大到小补
    rem = n_total - alloc.sum()
    for i in np.argsort(-weights)[:rem]:
        alloc[i] += 1
    out = {}
    for q, k in zip(QUALITY_ORDER, alloc):
        out[q] = min(int(k), FULL_N[q])
    return out


def build_subset(src_path: Path, dst_path: Path, n_total: int, seed: int = 0):
    """从源 hdf5 抽取子集写入目标 hdf5（按质量组轮转均匀抽样）。"""
    alloc = take_subset(n_total)
    rng = np.random.default_rng(seed)
    with h5py.File(src_path, "r") as src, \
            h5py.File(dst_path, "w") as dst:
        for q in QUALITY_ORDER:
            g = src[q]
            n_full = len(g["episode_lengths"])
            n_take = alloc[q]
            if n_take == 0:
                continue
            # 无放回随机抽样（固定 seed 保证可复现），保证覆盖整个数据分布
            n_take = min(n_take, n_full)
            idx = sorted(rng.choice(n_full, size=n_take, replace=False)
                         .tolist())
            ep_bounds = np.concatenate([[0], np.cumsum(g["episode_lengths"][:])])
            take = []
            for e in idx:
                take.append(np.arange(ep_bounds[e], ep_bounds[e + 1]))
            rows = np.concatenate(take)
            out = dst.create_group(q)
            out.create_dataset("actions", data=g["actions"][rows])
            out.create_dataset("dones", data=g["dones"][rows])
            out.create_dataset("episode_lengths",
                               data=np.array([len(t) for t in take],
                                             dtype=np.int64))
            out.create_dataset("images", data=g["images"][rows])
            out.create_dataset("rewards", data=g["rewards"][rows])
            out.create_dataset("states", data=g["states"][rows])
            for k, v in g.attrs.items():
                out.attrs[k] = v
    return alloc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", nargs="+", type=int, default=[10, 30, 100],
                    help="每个子集的回合总数")
    ap.add_argument("--src", default=str(HDF5), help="源数据集路径")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.src)
    out_dir = Path(__file__).resolve().parent / "subsets"
    out_dir.mkdir(exist_ok=True)
    for n in args.sizes:
        dst = out_dir / ("sub%d.hdf5" % n)
        alloc = build_subset(src, dst, n, seed=args.seed)
        summary = {"n_total": int(sum(alloc.values())), "alloc": alloc}
        (dst.with_suffix(".json")).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print("[sub%d] %s -> %s" % (n, json.dumps(summary, ensure_ascii=False),
                                    dst))


if __name__ == "__main__":
    main()
