"""从 EuRoC MH_01_easy.bag 提取 /imu0 与真值位置 -> npz（可重复运行，已存在则跳过）。

用法：python pilot/euroc_extract.py [--bag D:\\...\\MH_01_easy.bag]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BAG = Path(r"D:\trae-workspace\data\euroc\raw\MH_01_easy.bag")
OUT_DIR = Path(r"D:\trae-workspace\data\euroc\processed")

IMU_TOPICS = ("/imu0",)
GT_TOPICS = ("/leica/position", "/vicon0/pose", "/vicon0/sampled_pose",
             "/vicon/firefly_sbx/firefly_sbx",
             "/groundtruth/pose", "/state_groundtruth_estimate0")


def _stamp_sec(stamp):
    """ROS1 time -> seconds."""
    if hasattr(stamp, "sec"):
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9
    return float(stamp.to_sec())


def _gt_xyz(msg, msgtype):
    if "PointStamped" in msgtype:
        p = msg.point
        return p.x, p.y, p.z
    if "PoseStamped" in msgtype:
        p = msg.pose.position
        return p.x, p.y, p.z
    if "Odometry" in msgtype:
        p = msg.pose.pose.position
        return p.x, p.y, p.z
    if "TransformStamped" in msgtype:
        p = msg.transform.translation
        return p.x, p.y, p.z
    raise ValueError(f"unsupported gt msgtype {msgtype}")


def inspect(bag):
    from rosbags.rosbag1 import Reader
    with Reader(bag) as reader:
        print("bag:", bag, "duration(s)=", (reader.end_time - reader.start_time) / 1e9,
              "messages=", sum(c.msgcount for c in reader.connections))
        for c in sorted(reader.connections, key=lambda x: -x.msgcount):
            print(f"  {c.topic:30s} {c.msgtype:40s} n={c.msgcount}")


def extract(bag, out_dir=OUT_DIR, name="MH01"):
    out_dir.mkdir(parents=True, exist_ok=True)
    imu_path = out_dir / f"{name}_imu.npz"
    gt_path = out_dir / f"{name}_gt.npz"
    if imu_path.exists() and gt_path.exists():
        print("[extract] npz already exist -> skip")
        return imu_path, gt_path

    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    typestore = get_typestore(Stores.ROS1_NOETIC)

    imu_t, gyro, acc = [], [], []
    gt_t, gt_p, gt_topic = [], [], None
    with Reader(bag) as reader:
        conns = list(reader.connections)
        imu_conns = [c for c in conns if c.topic in IMU_TOPICS]
        gt_conns = [c for c in conns if c.topic in GT_TOPICS]
        if not imu_conns:
            raise RuntimeError("no /imu0 connection found")
        if not gt_conns:
            raise RuntimeError("no groundtruth connection found")
        gt_topic = gt_conns[0].topic
        print(f"[extract] imu={imu_conns[0].topic}({imu_conns[0].msgtype}) "
              f"gt={gt_conns[0].topic}({gt_conns[0].msgtype})")
        for conn, ts, raw in reader.messages(connections=imu_conns + gt_conns):
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            if conn.topic in IMU_TOPICS:
                st = _stamp_sec(msg.header.stamp)
                w, a = msg.angular_velocity, msg.linear_acceleration
                imu_t.append(st)
                gyro.append((w.x, w.y, w.z))
                acc.append((a.x, a.y, a.z))
            else:
                st = _stamp_sec(msg.header.stamp)
                x, y, z = _gt_xyz(msg, conn.msgtype)
                gt_t.append(st)
                gt_p.append((x, y, z))

    imu_t = np.asarray(imu_t, float)
    order = np.argsort(imu_t)
    imu_t, gyro, acc = imu_t[order], np.asarray(gyro, float)[order], np.asarray(acc, float)[order]
    np.savez_compressed(imu_path, t=imu_t, gyro=gyro, acc=acc)

    gt_t = np.asarray(gt_t, float)
    gt_p = np.asarray(gt_p, float)
    order = np.argsort(gt_t)
    gt_t, gt_p = gt_t[order], gt_p[order]
    np.savez_compressed(gt_path, t=gt_t, pos=gt_p, topic=gt_topic)

    dt = np.diff(imu_t)
    print(f"[extract] imu n={len(imu_t)} t=[{imu_t[0]:.3f},{imu_t[-1]:.3f}] "
          f"dt_med={np.median(dt)*1e3:.3f}ms |g| med={np.median(np.linalg.norm(gyro,axis=1)):.4f} "
          f"|a| med={np.median(np.linalg.norm(acc,axis=1)):.4f}")
    print(f"[extract] gt  n={len(gt_t)} t=[{gt_t[0]:.3f},{gt_t[-1]:.3f}] "
          f"dt_med={np.median(np.diff(gt_t))*1e3:.2f}ms pos_range="
          f"{np.ptp(gt_p, axis=0).round(3)}")
    print(f"[extract] saved -> {imu_path} , {gt_path}")
    return imu_path, gt_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", type=Path, default=DEFAULT_BAG)
    ap.add_argument("--name", default="MH01", help="序列短名，如 MH02 / MH03 / V101（默认 MH01）")
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()
    if args.inspect:
        inspect(args.bag)
    else:
        extract(args.bag, name=args.name)
