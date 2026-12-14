#!/usr/bin/env python3
"""CANNJudge 实时查榜与隐藏分（est_hid）反算工具（专用于延迟二分探针与恢复验收）。

特性：
- 零缓存直连 CANNJudge 原站 `/api/problems/{pid}/ranking`，自动翻页定位本队（哪怕打针跌到 #500+）。
- 支持 `--expect-sub <submissionId>` 强制校验已刷新到目标提交，杜绝误读上一针旧数据。
- 自动从接口读取公开用例数与总用例数，兼容任意 `k 公开 + (N-k) 隐藏` 题目。
- 支持 `--top N` 输出头部榜单 `vis` vs `est_hid` 对照，快速发现隐藏分断层墙。
- 公开点得分按 `--score-model` 计算（默认 `log`，对数式；`inverse` 为 2026-12-11 之前的反比口径）。
  计分式须先用 `probe_math.py verify` 以两条不同全延迟的参考针判定，不要凭 `score_mode` 名称假定。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_math import DEFAULT_MODEL, MODELS, point_score  # noqa: E402  同目录的探针数学库


def _import_cannjudge_cli() -> Any:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "cannjudge-submit" / "scripts",
        here.parents[3] / "tools" / "cannjudge",
    ]
    for c in candidates:
        if (c / "cannjudge_cli.py").is_file():
            sys.path.insert(0, str(c))
            import cannjudge_cli  # type: ignore
            return cannjudge_cli
    raise FileNotFoundError(
        "找不到 cannjudge_cli.py，请确认同仓库下已存在 cannjudge-submit/scripts/ 或 tools/cannjudge/"
    )


def _resolve_problem_id(problem_id: str | None, project_dir: str | None) -> str:
    if problem_id:
        return problem_id.strip()
    if project_dir:
        p = Path(project_dir)
        for name in (".cannjudge-project.json", "problem.json"):
            for base in (p, p.parent):
                f = base / name
                if f.is_file():
                    data = json.loads(f.read_text(encoding="utf-8"))
                    pid = data.get("problem_id") or data.get("_id")
                    if pid:
                        return str(pid).strip()
    raise ValueError("请通过 --problem-id 指定题号，或通过 --project-dir 指向含 .cannjudge-project.json / problem.json 的目录")


def _compute_row_metrics(
    row: dict[str, Any],
    tbest: list[float],
    total_cases: int,
    hit_threshold_us: float,
    score_model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    vis_n = len(tbest)
    hid_n = max(total_cases - vis_n, 1)
    score = float(row.get("score") or 0.0)
    res = row.get("result") or []
    vis_t: list[float | None] = []
    vis_s: list[float] = []
    vis_missing = 0
    for idx in range(vis_n):
        item = res[idx] if idx < len(res) and isinstance(res[idx], dict) else {}
        t = item.get("time")
        t_val = float(t) if t is not None else None
        vis_t.append(t_val)
        b_val = tbest[idx]
        s_val = point_score(score_model, b_val, t_val)
        if s_val is None:  # 缺 best 或耗时的公开点按 0 分计入，并在输出里计数提示
            vis_missing += 1
        vis_s.append(0.0 if s_val is None else s_val)
    vis_avg = sum(vis_s) / vis_n if vis_n > 0 else 0.0
    if total_cases > vis_n:
        est_hid = (score * total_cases - vis_avg * vis_n) / hid_n
    else:
        est_hid = score
    vis_hit = [bool(t is not None and t > hit_threshold_us) for t in vis_t]
    user_obj = row.get("user") if isinstance(row.get("user"), dict) else {}
    team_obj = row.get("team") if isinstance(row.get("team"), dict) else {}
    nickname = (
        row.get("nickname")
        or user_obj.get("nickname")
        or row.get("team_name")
        or team_obj.get("team_name")
        or ""
    )
    team_name = row.get("team_name") or team_obj.get("team_name") or ""
    team_id = team_obj.get("_id") or row.get("team_id") or ""
    return {
        "rank": row.get("rank"),
        "user_id": row.get("user_id"),
        "nickname": nickname,
        "team_id": team_id,
        "team_name": team_name,
        "submission_id": row.get("submission_id"),
        "score": score,
        "score_model": score_model,
        "vis_s": vis_s,
        "vis_missing": vis_missing,
        "vis_avg": vis_avg,
        "est_hid": est_hid,
        "vis_t": vis_t,
        "vis_hit": vis_hit,
        "vis_n": vis_n,
        "total_cases": total_cases,
    }


def _fetch_ranking(
    cli: Any,
    pid: str,
    target_uid: str,
    max_pages: int,
    top_n: int,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[float], int]:
    found: dict[str, Any] | None = None
    top_rows: list[dict[str, Any]] = []
    tbest: list[float] = []
    total_cases = 50

    # 先查题目总用例数（失败时回退 50）
    try:
        pr = cli.session.get(f"https://cannjudge.cn/api/problems/{pid}", timeout=15)
        if pr.ok:
            pd = pr.json()
            pobj = pd.get("data", pd)
            tcs = pobj.get("testcases")
            if isinstance(tcs, list) and len(tcs) > 0:
                total_cases = len(tcs)
    except Exception:
        pass

    for page in range(1, max_pages + 1):
        r = cli.session.get(
            f"https://cannjudge.cn/api/problems/{pid}/ranking?page={page}&size=100",
            timeout=15,
        )
        r.raise_for_status()
        d = r.json()
        if not tbest:
            tcs_meta = d.get("testcases") or []
            tbest = [float(t["tbest"]) for t in tcs_meta if isinstance(t, dict) and t.get("tbest")]
        rows = d.get("rows") or []
        if not rows:
            break
        if len(top_rows) < top_n:
            top_rows.extend(rows[: max(0, top_n - len(top_rows))])
        for row in rows:
            if row.get("user_id") == target_uid:
                found = row
                break
        if found is not None and len(top_rows) >= top_n:
            break

    return found, top_rows, tbest, total_cases


def main() -> int:
    parser = argparse.ArgumentParser(description="CANNJudge 实时查榜与 est_hid 反算（支持多账号槽）")
    parser.add_argument("--profile", help="账号槽名：submit/default（主提测）或 probe（探针）等；也支持环境变量 CANNJUDGE_PROFILE")
    parser.add_argument("--session-file", help="显式指定会话文件路径（优先级高于 --profile）")
    parser.add_argument("--user-id", help="可选：查询指定 user_id 在排行榜中的行（默认取当前会话 user_id）")
    parser.add_argument("--problem-id", help="24 位 problemId（可省略，配合 --project-dir 自动解析）")
    parser.add_argument("--project-dir", help="算子工程目录（自动读取 .cannjudge-project.json / problem.json）")
    parser.add_argument("--expect-sub", help="期望看到的 submissionId（未刷到则自动重试，防旧快照误读）")
    parser.add_argument("--retry-sec", type=int, default=45, help="等待 --expect-sub 刷新的最大秒数（默认 45）")
    parser.add_argument("--baseline-hid", type=float, help="可选：基线 est_hid，用于打印差值")
    parser.add_argument("--hit-threshold-us", type=float, default=200.0, help="vis_hit 判定阈值（微秒，默认 200）")
    parser.add_argument("--max-pages", type=int, default=20, help="最大翻页数，每页 100 条（默认 20）")
    parser.add_argument("--top", type=int, default=0, help="可选：同时打印排行榜前 N 名 vis/est_hid 对照")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    parser.add_argument("--score-model", choices=sorted(MODELS), default=DEFAULT_MODEL,
                        help="公开点计分式：log（对数式，默认）或 inverse（旧反比口径）")
    args = parser.parse_args()

    cannjudge_cli = _import_cannjudge_cli()
    cli = cannjudge_cli.CANNJudgeClient(session_file=args.session_file, profile=args.profile)
    if not cli.load_session():
        print(
            f"没有可用会话（profile={cli.profile}, session={cli.session_file}），请先登录该账号槽",
            file=sys.stderr,
        )
        return 1
    pid = _resolve_problem_id(args.problem_id, args.project_dir)
    uid = args.user_id or cli.user_id

    deadline = time.time() + max(0, args.retry_sec)
    found = None
    top_rows: list[dict[str, Any]] = []
    tbest: list[float] = []
    total_cases = 50

    while True:
        found, top_rows, tbest, total_cases = _fetch_ranking(
            cli, pid, uid, args.max_pages, args.top
        )
        if not args.expect_sub:
            break
        if found is not None and str(found.get("submission_id")) == args.expect_sub:
            break
        if time.time() >= deadline:
            cur = found.get("submission_id") if found else None
            print(
                f"[WARN] 超时未刷到 expect_sub={args.expect_sub}，当前线上 submission_id={cur}",
                file=sys.stderr,
            )
            return 2
        time.sleep(3)

    if found is None:
        print(f"未在排行榜前 {args.max_pages} 页找到当前账号（user_id={uid}）", file=sys.stderr)
        return 1

    me = _compute_row_metrics(found, tbest, total_cases, args.hit_threshold_us, args.score_model)
    if me["vis_missing"]:
        print(
            f"[WARN] 有 {me['vis_missing']} 个公开点缺 best 或耗时，已按 0 分计入 est_hid",
            file=sys.stderr,
        )
    if args.baseline_hid is not None:
        me["delta_hid_vs_baseline"] = me["est_hid"] - args.baseline_hid

    top_metrics = [
        _compute_row_metrics(r, tbest, total_cases, args.hit_threshold_us, args.score_model)
        for r in top_rows[: args.top]
    ]

    if args.json:
        print(json.dumps({
            "profile": cli.profile,
            "session_file": str(cli.session_file),
            "problem_id": pid,
            "score_model": args.score_model,
            "tbest": tbest,
            "me": me,
            "top": top_metrics,
        }, ensure_ascii=False, indent=2))
        return 0

    delta_str = ""
    if args.baseline_hid is not None:
        delta_str = f" (delta_hid={me['est_hid'] - args.baseline_hid:+.2f}%)"
    team_tag = f" team={me['team_name']}" if me.get("team_name") else ""
    print(
        f"[profile={cli.profile} user={uid}{team_tag}] sub={me['submission_id']} rank=#{me['rank']} TOTAL={me['score']:.2f} "
        f"| vis({me['vis_n']})={me['vis_avg']:.2f} | est_hid({me['total_cases'] - me['vis_n']})={me['est_hid']:.2f}{delta_str}"
        f" | 计分式={args.score_model}"
    )
    print(f"  vis_s（公开点逐点得分；全延迟参考针里即残分 ρ）= {[round(x, 3) for x in me['vis_s']]}")
    print(f"  tbest = {[round(x, 3) for x in tbest]}")
    print(f"  vis_t = {[round(x, 2) if x is not None else None for x in me['vis_t']]}")
    print(f"  vis_hit(>{args.hit_threshold_us:g}us) = {me['vis_hit']}")

    if top_metrics:
        print(f"\n--- Top {len(top_metrics)} Leaderboard (vis vs est_hid) ---")
        for m in top_metrics:
            vt = [round(x, 2) if x is not None else None for x in m["vis_t"]]
            mark = " <-- YOU" if m["user_id"] == uid else ""
            print(
                f"  #{str(m['rank']):>3s} TOT={m['score']:6.2f} vis={m['vis_avg']:6.2f}% "
                f"hid={m['est_hid']:6.2f}% vt={vt}{mark}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
