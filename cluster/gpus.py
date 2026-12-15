#!/usr/bin/env python3
import os
import re
import sys
import shutil
import argparse
import datetime
import subprocess
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--nodes", action="store_true", help="list every GPU node")
    parser.add_argument("-u", "--users", action="store_true", help="GPU usage by user")
    parser.add_argument("-a", "--all", action="store_true", help="same as -n -u")
    parser.add_argument("-t", "--type", default="", help="only GPU types containing this")
    parser.add_argument("-p", "--partition", default="", help="only partitions containing this")
    parser.add_argument("-m", "--mine", action="store_true", help="only partitions you can use")
    parser.add_argument("-e", "--estimate", action="store_true", help="start-time estimate per partition (sbatch --test-only)")
    parser.add_argument("-g", "--gpus", type=int, default=1, help="GPUs per job for --estimate")
    parser.add_argument("-C", "--constraint", default="", help="constraint for --estimate, e.g. sm_80&vram48")
    parser.add_argument("-T", "--time", default="12:00:00", help="time limit for --estimate")
    parser.add_argument("-A", "--account", default="", help="account for --estimate (default: your default account)")
    args = parser.parse_args()
    if args.all:
        args.nodes = True
        args.users = True

    ident = load_identity()
    parts = load_partitions()
    qos = load_qos()
    nodes = load_nodes()
    jobs = load_jobs()
    acc = {name: access(p, ident) for name, p in parts.items()}

    def keep_part(name: str) -> bool:
        if "gres/gpu" not in parts[name].get("TRES", ""):
            return False
        if args.partition.lower() not in name.lower():
            return False
        return not (args.mine and acc[name][0] != "yes")

    kept = []
    for nd in nodes:
        nd["parts"] = [p for p in nd["parts"] if p in parts and keep_part(p)]
        for key in ("gpus", "used", "free", "blocked", "off"):
            nd[key] = {t: v for t, v in nd[key].items() if args.type.lower() in t.lower()}
        if nd["parts"] and nd["gpus"]:
            kept.append(nd)
    nodes = kept
    if not nodes:
        sys.exit("No GPU nodes match these filters.")

    def mine(nd: dict) -> bool:
        return any(acc[p][0] == "yes" for p in nd["parts"])

    def part_token(p: str) -> str:
        a = acc[p][0]
        if a == "yes":
            return cyan(p) if acc[p][2] else green(p)
        return yellow(p) if a == "?" else dim(p)

    # Header
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    print(bold("Slurm GPUs") + dim("  %s  |  user %s  |  default account %s  |  %s" % (
        ident["cluster"],
        ident["user"],
        ident["default"],
        now,
    )))

    # GPU types
    T = defaultdict(lambda: defaultdict(int))
    Tparts = defaultdict(set)
    for nd in nodes:
        for t in nd["gpus"]:
            x = T[t]
            x["nodes"] += 1
            for key in ("gpus", "used", "free", "blocked", "off"):
                x[key] += nd[key][t]
            if mine(nd):
                x["mine"] += nd["free"][t]
            Tparts[t].update(nd["parts"])
    rows = []
    for t in sorted(T, key=lambda t: (-T[t]["mine"], -T[t]["free"], -T[t]["gpus"])):
        x = T[t]
        rows.append([
            bold(t),
            vram(t),
            str(x["nodes"]),
            meter(x["free"], x["gpus"]),
            num(x["mine"], "32;1"),
            num(x["used"], ""),
            num(x["blocked"], "33"),
            num(x["off"], "31"),
            [part_token(p) for p in sorted(Tparts[t], key=lambda p: (acc[p][0] != "yes", p))],
        ])
    table(
        "GPU types",
        ["GPU", "VRAM GB", "Nodes", "Free / Total", "Free for you", "Used", "Blocked", "Offline", "Partitions"],
        rows,
        "lrrlrrrrl",
        8,
    )

    # Partitions
    P = defaultdict(lambda: defaultdict(int))
    Ptypes = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for nd in nodes:
        for p in nd["parts"]:
            for t in nd["gpus"]:
                P[p]["total"] += nd["gpus"][t]
                P[p]["free"] += nd["free"][t]
                Ptypes[p][t][0] += nd["free"][t]
                Ptypes[p][t][1] += nd["gpus"][t]
    for j in jobs:
        for p in j["parts"]:
            if p in P:
                P[p]["run" if j["state"] == "RUNNING" else "pend"] += j["gpus"]
    order = {"yes": 0, "?": 1, "no": 2}
    rows = []
    for p in sorted(P, key=lambda p: (order[acc[p][0]], not acc[p][2], -P[p]["free"], p)):
        a, detail, private = acc[p]
        mark = cyan("lab only") if private else green("yes") if a == "yes" else yellow("?") if a == "?" else red("no")
        pm = parts[p].get("PreemptMode", "OFF")
        tokens = []
        for t, (f, tot) in sorted(Ptypes[p].items(), key=lambda kv: -kv[1][0]):
            tokens.append("%s %s" % (t, (green(str(f)) if f else dim("0")) + dim("/%d" % tot)))
        rows.append([
            bold(p) if a == "yes" else p,
            mark,
            detail if a == "yes" else dim(detail),
            meter(P[p]["free"], P[p]["total"]),
            num(P[p]["run"], ""),
            num(P[p]["pend"], "33"),
            parts[p].get("PriorityTier", "?"),
            dim("-") if pm == "OFF" else yellow(pm.lower()),
            tokens,
        ])
    table(
        "Partitions",
        ["Partition", "Access", "Accounts / reason", "Free / Total", "Running", "Pending", "Tier", "Preempt", "Free/total by GPU type"],
        rows,
        "llllrrrll",
        8,
    )

    # Your access: fairshare, QoS caps and what you and the lab hold now
    lab_accounts = {a for a, _, _ in ident["assocs"]}
    rows = []
    for a in sorted(lab_accounts):
        rows.append([
            bold(a) + (dim(" (default)") if a == ident["default"] else ""),
            ident["levelfs"].get(a, "?"),
            str(sum(j["gpus"] for j in jobs if j["account"] == a and j["user"] == ident["user"] and j["state"] == "RUNNING")),
            str(sum(j["gpus"] for j in jobs if j["account"] == a and j["state"] == "RUNNING")),
        ])
    table(
        "Your accounts",
        ["Account", "Account LevelFS", "Your GPUs running", "Account GPUs running"],
        rows,
        "lrrr",
    )
    rows = []
    for p in sorted(P, key=lambda p: (not acc[p][2], -int(parts[p].get("PriorityTier", "0")), p)):
        if acc[p][0] != "yes":
            continue
        limits = qos.get(parts[p].get("QoS", ""), {})
        mine_run = sum(j["gpus"] for j in jobs if p in j["parts"] and j["user"] == ident["user"] and j["state"] == "RUNNING")
        mine_pend = sum(j["gpus"] for j in jobs if p in j["parts"] and j["user"] == ident["user"] and j["state"] == "PENDING")
        lab_run = sum(j["gpus"] for j in jobs if p in j["parts"] and j["account"] in lab_accounts and j["state"] == "RUNNING")
        rows.append([
            cyan(bold(p)) if acc[p][2] else bold(p),
            parts[p].get("QoS", "-"),
            limits.get("user", dim("-")),
            limits.get("account", dim("-")),
            num(mine_run, "1"),
            num(mine_pend, "33"),
            num(lab_run, "1"),
            meter(P[p]["free"], P[p]["total"]),
        ])
    table(
        "Your GPU access by partition",
        ["Partition", "QoS", "GPU cap / user", "GPU cap / account", "You running", "You pending", "Your accounts running", "Free / Total"],
        rows,
        "lllrrrrl",
    )

    # Start-time estimates
    if args.estimate:
        account = args.account or ident["default"]
        rows = []
        for p in sorted(P, key=lambda p: (not acc[p][2], p)):
            if acc[p][0] != "yes" or account not in acc[p][1]:
                continue
            start, where, preempts = estimate(p, account, args.gpus, args.constraint, args.time)
            if "non-GPU partition" not in where:
                rows.append([bold(p), start, where, preempts])
        table(
            "Start estimates: %d GPU, %s, -C '%s', account %s" % (args.gpus, args.time, args.constraint, account),
            ["Partition", "Start", "Node", "Would preempt"],
            rows,
            "llll",
        )

    # Users
    if args.users:
        U = defaultdict(lambda: [0, 0, 0, 0])
        for j in jobs:
            if not any(keep_part(p) for p in j["parts"] if p in parts):
                continue
            u = U[j["user"]]
            if j["state"] == "RUNNING":
                u[0] += j["gpus"]
                u[2] += 1
            else:
                u[1] += j["gpus"]
                u[3] += j["njobs"]
        rows = []
        for name, (r, pd, nr, npd) in sorted(U.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[:25]:
            label = cyan(bold(name + " (you)")) if name == ident["user"] else name
            rows.append([label, num(r, "1"), num(pd, "33"), num(nr, ""), num(npd, "")])
        table(
            "GPU usage by user (top 25)",
            ["User", "GPUs running", "GPUs pending", "Jobs running", "Jobs pending"],
            rows,
            "lrrrr",
        )

    # Nodes
    if args.nodes:
        rows = []
        for nd in sorted(nodes, key=lambda n: (min(n["gpus"]), n["name"])):
            st = nd["state"]
            if nd["offline"]:
                st = red(st)
            elif any(nd["blocked"].values()):
                st = yellow(st)
            elif "idle" in st:
                st = green(st)
            for t in sorted(nd["gpus"]):
                rows.append([
                    nd["name"],
                    st,
                    t,
                    meter(nd["free"][t], nd["gpus"][t]),
                    "%d/%d" % (nd["cpu_free"], nd["cpu_tot"]),
                    "%d/%d" % (nd["mem_free"], nd["mem_tot"]),
                    [part_token(p) for p in nd["parts"]] + ([red("reason: " + nd["reason"])] if nd["reason"] else []),
                ])
        table(
            "Nodes",
            ["Node", "State", "GPU", "Free / Total", "Free CPU", "Free mem GB", "Partitions"],
            rows,
            "lllrrrl",
            6,
        )

    print(dim(
        "\nFree: unallocated GPUs on nodes that are up and still have a free CPU and memory."
        "\nFree for you: free GPUs in partitions you can submit to."
        "\nBlocked: unallocated GPUs on nodes whose CPUs or memory are fully allocated."
        "\nOffline: GPUs on down, drained, draining or maintenance nodes."
        "\nTier: a higher partition PriorityTier is scheduled first and preempts jobs in lower preemptible tiers."
        "\nPartition colors: cyan = lab only, green = you can submit, dim = you cannot, yellow = unknown."
    ))


# ------------------------------------------------------------------ shell and parsing

KV_RE = re.compile(r"(\S+?)=(.*?)(?=\s+\S+?=|\s*$)")
GRES_RE = re.compile(r"gpu:(?:([^:,()]+):)?(\d+)")
ANSI_RE = re.compile(r"\033\[[0-9;]*m")
COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ

OFFLINE_FLAGS = {
    "DOWN", "DRAIN", "DRAINING", "DRAINED", "FAIL", "FAILING", "MAINT", "NOT_RESPONDING",
    "POWERING_DOWN", "REBOOT_REQUESTED", "REBOOT_ISSUED", "INVALID", "INVALID_REG", "UNKNOWN", "FUTURE",
}

VRAM_GB = {
    "gh200": "96", "h200_nvl": "141", "h200": "141", "h100": "80", "a100": "40/80",
    "a40": "48", "l40s": "48", "l40": "48", "a16": "16", "l4": "24", "a4000": "16",
    "a5000": "24", "a6000": "48", "rtx_8000": "48", "rtx_6000": "24", "v100": "16/32",
    "p100": "16", "t4": "16", "titan_x": "12", "titan_rtx": "24", "1080_ti": "11",
    "2080_ti": "11", "2080": "8", "m40": "12/24", "rtx_pro_6000_blackwell_server_edition": "96",
}


def run(cmd: List[str]) -> str:
    return subprocess.run(cmd, stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout


def parse_records(text: str) -> List[Dict[str, str]]:
    return [dict(KV_RE.findall(line)) for line in text.splitlines() if "=" in line]


def parse_tres(s: Optional[str]) -> Dict[str, str]:
    return dict(part.split("=", 1) for part in (s or "").split(",") if "=" in part)


def to_int(s: Optional[str]) -> int:
    m = re.match(r"\d+", s or "")
    return int(m.group(0)) if m else 0


def lowerset(s: Optional[str]) -> Set[str]:
    return {x.strip().lower() for x in (s or "").split(",") if x.strip()}


def array_size(spec: Optional[str]) -> int:
    if not spec:
        return 1
    total = 0
    for part in spec.split("%")[0].split(","):
        lo, _, hi = part.partition("-")
        hi = hi.split(":")[0]
        total += (to_int(hi) - to_int(lo) + 1) if hi else 1
    return max(total, 1)


def vram(gpu_type: str) -> str:
    m = re.search(r"(\d+)gb", gpu_type)
    return m.group(1) if m else VRAM_GB.get(gpu_type, "?")


# ------------------------------------------------------------------ data loading


def load_nodes() -> List[dict]:
    nodes = []
    for r in parse_records(run(["scontrol", "show", "node", "-o"])):
        gpus = defaultdict(int)
        for t, n in GRES_RE.findall(r.get("Gres", "")):
            gpus[t or "untyped"] += int(n)
        if not gpus:
            continue
        alloc = parse_tres(r.get("AllocTRES"))
        used = {}
        for t in gpus:
            key = alloc.get("gres/gpu:" + t)
            if key is None and len(gpus) == 1:
                key = alloc.get("gres/gpu", "0")
            used[t] = min(to_int(key), gpus[t])
        state = r.get("State", "UNKNOWN")
        offline = bool(set(state.replace("*", "+NOT_RESPONDING").split("+")) & OFFLINE_FLAGS)
        cpu_tot = to_int(r.get("CPUTot"))
        cpu_free = cpu_tot - to_int(r.get("CPUAlloc"))
        mem_tot = to_int(r.get("RealMemory")) // 1024
        mem_free = mem_tot - to_int(r.get("AllocMem")) // 1024
        blocked = (not offline) and (cpu_free < 1 or mem_free < 1)
        reason = r.get("Reason", "")
        nodes.append({
            "name": r.get("NodeName", "?"),
            "state": state.lower(),
            "offline": offline,
            "parts": [p for p in r.get("Partitions", "").split(",") if p],
            "gpus": dict(gpus),
            "used": used,
            "free": {t: 0 if (offline or blocked) else gpus[t] - used[t] for t in gpus},
            "blocked": {t: gpus[t] - used[t] if blocked else 0 for t in gpus},
            "off": {t: gpus[t] if offline else 0 for t in gpus},
            "cpu_free": cpu_free,
            "cpu_tot": cpu_tot,
            "mem_free": mem_free,
            "mem_tot": mem_tot,
            "reason": "" if reason == "(null)" else reason,
        })
    return nodes


def load_partitions() -> Dict[str, Dict[str, str]]:
    recs = parse_records(run(["scontrol", "show", "partition", "-o"]))
    return {r["PartitionName"]: r for r in recs if "PartitionName" in r}


def load_qos() -> Dict[str, Dict[str, str]]:
    out = {}
    for line in run(["sacctmgr", "-nP", "show", "qos", "format=name,maxtresperuser,maxtrespa,grptres"]).splitlines():
        name, per_user, per_account, grp = line.split("|")
        limits = {}
        for key, tres in (("user", per_user), ("account", per_account or grp)):
            gpu = parse_tres(tres).get("gres/gpu")
            if gpu:
                limits[key] = gpu
        out[name] = limits
    return out


def load_identity() -> dict:
    user = os.environ["USER"]
    groups = set(run(["id", "-Gn"]).split())
    cluster = re.search(r"^ClusterName\s*=\s*(\S+)", run(["scontrol", "show", "config"]), re.M).group(1)
    assocs = []
    for line in run(["sacctmgr", "-nP", "show", "assoc", "user=" + user, "cluster=" + cluster, "format=account,partition,qos"]).splitlines():
        account, partition, qos = line.split("|")
        assocs.append((account.lower(), partition, lowerset(qos)))
    default = run(["sacctmgr", "-nP", "show", "user", user, "format=defaultaccount"]).strip()
    accounts = ",".join(sorted({a for a, _, _ in assocs}))
    levelfs = {}
    for line in run(["sshare", "-nP", "-A", accounts, "-o", "account,user,levelfs"]).splitlines():
        account, member, lfs = line.split("|")
        if not member:
            levelfs[account] = "%.2f" % float(lfs)
    return {
        "user": user,
        "groups": groups,
        "cluster": cluster,
        "assocs": assocs,
        "default": default,
        "levelfs": levelfs,
    }


def access(
    p: Dict[str, str],
    ident: dict
) -> Tuple[str, str, bool]:
    """Return (yes|no, accounts or reason, lab only)."""
    if p.get("State", "UP") != "UP":
        return "no", "partition " + p.get("State", "").lower(), False
    ag = p.get("AllowGroups", "ALL")
    if ag != "ALL" and not set(ag.split(",")) & ident["groups"]:
        return "no", "not in AllowGroups", False
    rows = [a for a in ident["assocs"] if a[1] in ("", p["PartitionName"])]
    if not rows:
        return "no", "no association", False
    aa = lowerset(p.get("AllowAccounts", "ALL"))
    private = "all" not in aa
    if private:
        rows = [a for a in rows if a[0] in aa]
        if not rows:
            return "no", "account not allowed", False
    da = lowerset(p.get("DenyAccounts"))
    rows = [a for a in rows if a[0] not in da]
    if not rows:
        return "no", "account denied", False
    aq = lowerset(p.get("AllowQos", "ALL"))
    if "all" not in aq:
        rows = [a for a in rows if not a[2] or a[2] & aq]
        if not rows:
            return "no", "QOS not allowed", False
    return "yes", ", ".join(sorted({a[0] for a in rows})), private


def load_jobs() -> List[dict]:
    jobs = []
    for r in parse_records(run(["scontrol", "show", "job", "-o"])):
        st = r.get("JobState", "")
        if st not in ("RUNNING", "PENDING"):
            continue
        tres = parse_tres(r.get("AllocTRES") if st == "RUNNING" else r.get("ReqTRES"))
        n = to_int(tres.get("gres/gpu"))
        if n == 0:
            continue
        mult = array_size(r.get("ArrayTaskId")) if st == "PENDING" else 1
        jobs.append({
            "state": st,
            "gpus": n * mult,
            "njobs": mult,
            "user": r.get("UserId", "?").split("(")[0],
            "account": r.get("Account", "?"),
            "parts": [p for p in r.get("Partition", "").split(",") if p],
        })
    return jobs


def estimate(
    partition: str,
    account: str,
    gpus: int,
    constraint: str,
    time: str
) -> Tuple[str, str, str]:
    cmd = ["sbatch", "--test-only", "-A", account, "-p", partition, "-N", "1", "--gpus=%d" % gpus,
           "-c", str(4 * gpus), "--mem=%dG" % (16 * gpus), "-t", time, "--wrap=true"]
    if constraint:
        cmd.append("--constraint=" + constraint)
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True).stdout
    m = re.search(r"to start at (\S+) .*on nodes (\S+)", out)
    if not m:
        err = [l for l in out.splitlines() if "error" in l.lower()]
        return red("no"), dim((err or ["?"])[-1].split("error:")[-1].strip()[:60]), ""
    start = datetime.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")
    wait = (start - datetime.datetime.now()).total_seconds() / 3600
    label = green("now") if wait < 0.05 else yellow("in %.1f h" % wait) if wait < 24 else red("in %.1f d" % (wait / 24))
    preempts = re.search(r"Preempts:\s*(\S.*)", out)
    return label + dim("  " + m.group(1)), m.group(2), preempts.group(1).strip() if preempts else dim("-")


# ------------------------------------------------------------------ rendering


def c(
    s: str,
    code: str
) -> str:
    return "\033[%sm%s\033[0m" % (code, s) if COLOR and code and s != "" else str(s)


def bold(s: str) -> str:
    return c(s, "1")


def dim(s: str) -> str:
    return c(s, "2")


def green(s: str) -> str:
    return c(s, "32")


def red(s: str) -> str:
    return c(s, "31")


def yellow(s: str) -> str:
    return c(s, "33")


def cyan(s: str) -> str:
    return c(s, "36")


def vlen(s: str) -> int:
    return len(ANSI_RE.sub("", s))


def pad(
    s: str,
    w: int,
    align: str
) -> str:
    gap = " " * (w - vlen(s))
    return gap + s if align == "r" else s + gap


def num(
    n: int,
    color: str
) -> str:
    return dim("0") if n == 0 else c(str(n), color)


def meter(
    free: int,
    total: int,
    width: int = 10
) -> str:
    if total == 0:
        return dim("-")
    k = max(int(round(width * free / total)), 1 if free > 0 else 0)
    color = "32" if free / total >= 0.25 else "33" if free > 0 else "31"
    numbers = "%s/%d" % (c(str(free), color + ";1") if free else dim("0"), total)
    return c("█" * k, color) + dim("░" * (width - k)) + " " + numbers


def table(
    title: str,
    headers: List[str],
    rows: List[list],
    align: str,
    wrap: Optional[int] = None
) -> None:
    """Draw a box table. Column `wrap` holds a list of tokens and wraps to fit the terminal."""
    if not rows:
        return
    term = shutil.get_terminal_size((160, 40)).columns
    ncol = len(headers)
    widths = [vlen(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i != wrap:
                widths[i] = max(widths[i], vlen(cell))
    if wrap is not None:
        full = max([vlen(", ".join(r[wrap])) for r in rows] + [vlen(headers[wrap])])
        room = term - (sum(w for i, w in enumerate(widths) if i != wrap) + 3 * ncol + 1)
        widths[wrap] = max(min(full, room), vlen(headers[wrap]), 16)

    def cell_lines(
        i: int,
        cell
    ) -> List[str]:
        if i != wrap:
            return [cell]
        lines, cur = [], ""
        for tok in cell:
            cand = tok if not cur else cur + ", " + tok
            if cur and vlen(cand) > widths[i]:
                lines.append(cur + ",")
                cur = tok
            else:
                cur = cand
        return lines + [cur]

    def rule(
        l: str,
        m: str,
        r: str
    ) -> str:
        return dim(l + m.join("─" * (w + 2) for w in widths) + r)

    def line(cells: List[str]) -> str:
        return dim("│") + dim("│").join(" " + pad(cells[i], widths[i], align[i]) + " " for i in range(ncol)) + dim("│")

    out = ["", bold(title), rule("┌", "┬", "┐"), line([bold(h) for h in headers]), rule("├", "┼", "┤")]
    for row in rows:
        cells = [cell_lines(i, cell) for i, cell in enumerate(row)]
        for k in range(max(len(x) for x in cells)):
            out.append(line([x[k] if k < len(x) else "" for x in cells]))
    out.append(rule("└", "┴", "┘"))
    print("\n".join(out))


if __name__ == "__main__":
    main()
