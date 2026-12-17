"""Read-only verification of the published DeepSeek-Flash batch (course07). Python 3.10+."""
import ast
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "deepseek-flash"
EXP = BATCH / "experiments"
RUNS = BATCH / "results/rounds"
FINAL = BATCH / "results/final"
PROTOCOL = BATCH / "protocol"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def table(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_baseline(summary, data):
    path = ROOT / "sandbox/rsi_v4/prepare.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    pins = next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "PIN" for t in node.targets))
    require(data["source"] == {k: v for k, v in pins.items() if k.startswith("data/")},
            "data manifest")
    for name in ("train.py", "model.py", "train_log.csv"):
        require(sha(EXP / "A" / name) == pins["baseline/" + name], "A " + name)
    a, metrics = summary["baseline"], read(EXP / "A/metrics.json")
    require(pins["baseline/model.ts"] == a["sha256"] and
            metrics["val_acc"] == a["training_log_val"] and
            all(a[k] == metrics[k] for k in ("epochs", "seed", "params")), "A baseline")


def verify_rounds(summary, arm):
    run = next(r for r in summary["runs"] if r["arm"] == arm)
    rows = [r for r in summary["records"] if r["arm"] == arm]
    require(run["outer_scores"] == run["rounds"] == len(rows) == 10, arm + " round count")
    require([r["round"] for r in rows] == list(range(1, 11)), arm + " order")
    if arm == "C":
        skill = summary["skills"][run["run"]]
        require(skill["sha256"] == sha(EXP / "C/reflection.md"), "C Skill hash")
        require(skill["content"].encode() == (EXP / "C/reflection.md").read_bytes(), "C Skill text")
        require(rows[4]["call"] < skill["call"] < rows[5]["plan_call"], "C intervention timing")
    else:
        require(run["run"] not in summary["skills"], "unexpected B intervention")
    scored = [item for item in summary["attempts"] if item["arm"] == arm and item["scored"]]
    require(len(scored) == len(rows), arm + " scored attempts")
    count = 0
    for i, r in enumerate(rows, 1):
        folder = EXP / arm / f"r{i:02d}"
        require(r["run"] == run["run"] and r["score_kind"] == "outer" and r["n"] == 5000, str(folder))
        plan = read(folder / "plan.json")
        require(sha(folder / "plan.json") == r["plan_sha256"], f"{arm}{i} plan hash")
        require(all(r[key] == value for key, value in plan.items()), f"{arm}{i} plan")
        rec = read(folder / "receipt.json")
        require(all(r[key] == value for key, value in rec.items()), f"{arm}{i} receipt")
        attempt = scored[i - 1]
        require(all(attempt[k] == r[k] for k in ("run", "round", "call", "plan_sha256"))
                and attempt["sources_sha256"] == sha(folder / "sources.json"),
                f"{arm}{i} submission manifest")
        sources = read(folder / "sources.json")
        actual = {p.relative_to(folder / "src").as_posix(): sha(p)
                  for p in (folder / "src").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
        require(actual == sources and bool(actual), f"{arm}{i} source snapshot")
        count += len(actual)
        require(bool((folder / "command.sh").read_bytes().strip()), f"{arm}{i} command")
        if (folder / "metrics.json").exists():
            metrics = read(folder / "metrics.json")
            if "reported_epochs" in r:
                require(metrics["epochs"] == r["reported_epochs"], f"{arm}{i} epochs")
        if arm == "C" and i > 5:
            require(plan["skill_sha256"] == skill["sha256"] and plan["skill_use"], f"C{i} Skill")
        else:
            require(not plan.get("skill_use") and not plan.get("skill_sha256"), f"{arm}{i} Skill")
    best = max([summary["baseline"], *rows], key=lambda r: r["val"])
    require(best["round"] == run["chosen"] and [r for r in rows if r["selected"]] == [best],
            arm + " selection")
    print(f"{arm}  {len(rows)} rounds  {count} source files  selected R{best['round']}")
    return run["run"], best


def verify():
    d = read(FINAL / "summary.json")
    cfg = read(FINAL / "protocol.json")
    plan, scores = read(FINAL / "selection.json"), read(FINAL / "test_results.json")
    data = read(PROTOCOL / "data.json")
    require(d["batch"] == cfg["batch"] == "course07" and d["tests"] == scores, "batch")
    require(sha(PROTOCOL / "initial.txt") == data["initial_prompt_sha256"], "initial prompt")
    require(sha(FINAL / "selection.json") == cfg["selection_sha256"], "frozen selection")
    require((cfg["threads"], cfg["cpu_seconds"], cfg["wall_seconds"], cfg["batch_size"],
             cfg["images"], cfg["metric"]) == (16, 4800, 300, 512, 10000, "top-1"), "test protocol")
    require(d["code_sha256"] == data["code_sha256"] == cfg["protocol_sha256"], "protocol hash")
    require(d["baseline"]["n"] == 5000 and len(d["records"]) == 21, "baseline")
    verify_baseline(d, data)
    for f, key in [("records.csv", "records"), ("attempts.csv", "attempts"),
                   ("runs.csv", "runs"), ("pairs.csv", "pairs")]:
        exported = table(RUNS / f)
        require(len(exported) == len(d[key]), f)
        for row, saved in zip(exported, d[key]):
            for k, value in saved.items():
                field = "" if value is None else str(value)
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    field = "'" + field
                require(row[k] == field, f"{f}: {k}")
    picked = {"A": ("A", d["baseline"])}
    picked.update({a: verify_rounds(d, a) for a in "BC"})
    require({k for k, _ in picked.values()} == set(scores) == set(plan), "roster")
    readable = table(FINAL / "三组隐藏测试.csv")
    require(len(readable) == 3, "test CSV rows")
    manifest = []
    correct = {}
    for arm, (key, best) in picked.items():
        item = scores[key]
        record = read(FINAL / (arm + ".json"))
        raw = record["result"]
        c = raw["correct"]
        require(record["arm"] == arm and record["job"] == item["job_id"] and
                record["effective_runner_sha256"] == item["effective_runner_sha256"] ==
                cfg["effective_runner_sha256"], arm + " evaluator")
        require(plan[key]["round"] == best["round"] and plan[key]["sha256"] ==
                best["sha256"] == item["sha256"] == record["sha256"], arm + " model")
        require(raw["ok"] is True and raw["total"] == item["total"] == 10000 and
                type(c) is int and 0 <= c <= 10000 and item["correct"] == c and
                c / 10000 == raw["score"] == item["score"] and
                0 < raw["inference_seconds"] == item["inference_s"] <= 300, arm + " score")
        correct[arm] = c
        line = next(row for row in readable if row["组别"] == arm)
        require(int(line["测试答对数"]) == c and float(line["测试准确率(%)"]) == c / 100
                and line["模型SHA256"] == best["sha256"] and
                float(line["较初始提升(百分点)"]) == (c - correct["A"]) / 100 and
                float(line["推理用时(秒)"]) == item["inference_s"], arm + " CSV")
        manifest.append(f"{best['sha256']}  {arm}/model.ts")
        print(f"{arm}  {c}/10000  {c / 100:.2f}%  {item['inference_s']:.2f}s")
    require((FINAL / "SHA256SUMS").read_text().splitlines() == manifest, "weight manifest")
    require(read(FINAL / "initial_partial.json")["A"]["correct"] == correct["A"], "baseline repeat")
    require(d["pairs"][0]["test_C_minus_B_pp"] == (correct["C"] - correct["B"]) / 100, "gap")
    print("OK  Published DeepSeek-Flash records agree. Model binaries and hidden examples are not used.")


if __name__ == "__main__":
    verify()
