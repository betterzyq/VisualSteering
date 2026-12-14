"""Audit the completed formal campaign and write the stage receipts from its outputs."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from check_stage0 import sha256
from stage1_data import atomic_write, load_json, read_jsonl, save_json
from stage6_score import FROZEN, PROTOCOL, verified_rows, write_tables
from stage6_efficiency import write_efficiency_table
from stage6_mme import mme_score
from stage6_metrics import trigger_result
from stage7_cases import caption_endings, case_report
from stage7_mme import mme_intervals


CORE = {"baseline", "revis-formula", "revis-repo", "unprotected-min", "image-protected",
        "mismatch-protected", "random-protected"}
ABLATIONS = {"affine-fixed", "image-strict", "image-r4", "image-r16", "image-uncentered"}
LENGTHS = {f"chair-{limit}-{method}" for limit in (64, 256) for method in ("baseline", "image-protected")}


def check_count(statuses, count, path):
    if statuses != {"ok": count}:
        raise ValueError(f"Expected {count} successful results for {path}, got {statuses}.")


def provenance(path, freeze_hash, data_hash):
    effective = path.parent / "effective.json"
    protocol = path.parents[1] / "protocol.json"
    details = load_json(effective) if effective.is_file() else {}
    metadata = details if "git_sha" in details else load_json(protocol)
    if (metadata["freeze_sha256"] != freeze_hash or metadata["git_dirty"]
            or metadata.get("manifest_sha256", data_hash) != data_hash):
        raise ValueError(f"Run metadata differs from the clean formal protocol for {path}.")
    return {"git_sha": metadata["git_sha"], "model": metadata["model"], "manifest_sha256": data_hash,
            "protocol": str(effective if metadata is details else protocol), "effective": details,
            "results": str(path), "result_sha256": sha256(path)}


def verify_efficiency(directory, output, freeze_hash, model):
    signature = output["signature"]
    path = directory / "manifest.jsonl"
    manifest = read_jsonl(path)
    if (sha256(path) != signature["manifest_sha256"] or signature["model"] != model
            or signature["freeze_sha256"] != freeze_hash or signature["git_dirty"]
            or output["settings"] != load_json(PROTOCOL)["efficiency"]):
        raise ValueError("Unexpected efficiency run signature.")
    raw = {}
    for method in (CORE - {"revis-repo"}) | {"image-strict", "affine-fixed"}:
        info = output["methods"][method]
        check_count(info["statuses"], 32, method)
        source = directory / f"{method}.jsonl"
        rows = verified_rows(source, manifest, qa=True)
        check_count(dict(Counter(row["status"] for row in rows)), 32, method)
        if (trigger_result(rows) != info["trace"]
                or any(len(row["generated_token_ids"]) != output["settings"]["new_tokens"] for row in rows)
                or any(median(row[k] for row in rows) != info[k][0]
                       for k in ("ttft_seconds", "decode_tokens_per_second", "model_generation_seconds"))):
            raise ValueError(f"Efficiency observations disagree for {method}.")
        raw[method] = sha256(source)
    return raw


def verify_tables(formal, report, efficiency_dir, efficiency):
    with TemporaryDirectory() as folder:
        temp = Path(folder)
        write_tables(temp, report)
        write_efficiency_table(temp / "efficiency-table.csv", efficiency)
        for path in temp.glob("*.csv"):
            actual = (efficiency_dir if path.name == "efficiency-table.csv" else formal) / path.name
            with path.open(newline="") as left, actual.open(newline="") as right:
                if Counter(map(tuple, csv.reader(left))) == Counter(map(tuple, csv.reader(right))):
                    continue
                raise ValueError(f"Table differs from the recorded scores: {actual}")


def verify(root):
    formal_dir = root / "stage6-formal"
    report_path = formal_dir / "formal-scores.json"
    report = load_json(report_path)
    frozen = load_json(FROZEN)
    freeze_hash = sha256(FROZEN)
    if report["freeze_sha256"] != freeze_hash or report["git_dirty"] or (
            report["bootstrap"] != load_json(PROTOCOL)["bootstrap"] or report["config_sha256"] != sha256(PROTOCOL)):
        raise ValueError("The report must come from the frozen inputs and a clean scoring checkout.")
    runs = {}
    for suite, specification in frozen["formal_manifests"].items():
        scored = report["suites"][suite]
        if (scored["manifest_sha256"] != specification["sha256"]
                or sha256(Path(scored["manifest_path"])) != specification["sha256"]):
            raise ValueError(f"Unexpected raw manifest checksum for {suite}.")
        required = set(CORE)
        if suite in {"adversarial", "chair", "pairs"}:
            required |= ABLATIONS
        if suite in {"adversarial", "pairs"}:
            required.add("vcd-greedy")
        if suite == "chair":
            required |= LENGTHS
        if missing := required - scored["methods"].keys():
            raise ValueError(f"Missing {suite} methods: {sorted(missing)}")
        runs[suite] = {}
        for method, result in scored["methods"].items():
            path = Path(result["file"])
            count = specification["rows"]
            check_count(result["statuses"], count, path)
            manifest = read_jsonl(path.parents[1] / "manifest.jsonl")
            rows = verified_rows(path, manifest, qa=suite != "chair")
            check_count(dict(Counter(row["status"] for row in rows)), count, path)
            if len({row["image_id"] for row in rows}) != specification["images"]:
                raise ValueError(f"Unexpected image coverage in {path}.")
            info = provenance(path, freeze_hash, scored["manifest_sha256"])
            if info["result_sha256"] != result["sha256"] or info["model"] != report["model"]:
                raise ValueError(f"Result hash or model differs for {path}.")
            runs[suite][method] = {**info, "rows": count, "images": specification["images"],
                                   "source_manifest": scored["manifest_path"],
                                   "input_rows_sha256": sha256(path.parents[1] / "manifest.jsonl")}
    native = report["native_hulluedit"]
    for method in ("hulluedit-repo", "native-llava-original"):
        info = native["methods"][method]
        result_path = Path(info["path"])
        if (info["metrics"]["generated"] != 3000 or sha256(result_path) != info["result_sha256"]
                or native["protocol"]["git_dirty"]):
            raise ValueError(f"Incomplete native comparison for {method}.")
    mme = root / "stage6-extensions/mme"
    mme_scores = load_json(mme / "mme-scores.json")
    manifest = read_jsonl(mme / "manifest.jsonl")
    if sha256(mme / "manifest.jsonl") != mme_scores["manifest_sha256"]:
        raise ValueError("MME scoring manifest changed.")
    mme_runs, mme_rows = {}, {}
    for method in ("baseline", "image-protected", "revis-formula"):
        result = mme_scores["methods"][method]
        path = mme / method / "results.jsonl"
        rows = verified_rows(path, manifest, qa=True)
        check_count(dict(Counter(row["status"] for row in rows)), 2374, path)
        if {**mme_score(rows), "result_sha256": sha256(path)} != result:
            raise ValueError(f"MME output changed: {method}.")
        mme_rows[method] = rows
        mme_runs[method] = provenance(path, freeze_hash, mme_scores["manifest_sha256"])
    mme_scores["bootstrap"] = mme_intervals(mme_rows, **report["bootstrap"])
    mme_statistics = formal_dir / "mme-intervals.json"
    save_json(mme_statistics, mme_scores["bootstrap"])
    efficiency_path = root / "stage6-efficiency/efficiency.json"
    efficiency = load_json(efficiency_path)
    raw = verify_efficiency(efficiency_path.parent, efficiency, freeze_hash, report["model"])
    verify_tables(formal_dir, report, efficiency_path.parent, efficiency)
    artifacts = {}
    for name, path in {
        "main": formal_dir / "formal-main.csv", "ablations": formal_dir / "formal-ablations.csv",
        "statistics": report_path, "native_hulluedit": formal_dir / "formal-native-hulluedit.csv",
        "mme": mme / "mme-scores.json", "mme_intervals": mme_statistics, "efficiency": efficiency_path.parent / "efficiency-table.csv",
    }.items():
        artifacts[name] = {"path": str(path), "sha256": sha256(path), "instructions": "README.md#阶段-6--正式评测"}
    index = {"freeze_sha256": freeze_hash, "scoring_git_sha": report["git_sha"], "model": report["model"],
             "formal": runs, "mme": mme_runs, "native_hulluedit": native, "efficiency": efficiency["signature"],
             "artifacts": artifacts, "efficiency_rows_sha256": raw}
    return report, mme_scores, efficiency, index


def pct(value):
    return f"{100 * value:.2f}%"


def comparison(report, suite, name, metric):
    entry = report["suites"][suite]["paired_intervals"][f"image-protected - {name}"][metric]
    lo, hi = entry["percentile_95"]
    return f"{entry['difference'] * 100:+.2f} 个百分点，95% 区间［{100 * lo:+.2f}，{100 * hi:+.2f}］"


def final_stage6(report, mme, index):
    lines = ["# 阶段 6 · 正式评测结果", "", "[运行说明与外部对照](stage6.md) · [复跑命令](../README.md#阶段-6--正式评测)",
             "", "| 数据集 | 方法 | 成功 / 样本 | 指标 |", "| --- | --- | ---: | --- |"]
    specs = {"chair": ("CHAIRi", "CHAIRs", "object_recall"), "pairs": ("both_correct_rate",),
             **{suite: ("f1", "recall", "fpr") for suite in ("adversarial", "random", "popular")}}
    for suite, keys in specs.items():
        for method, row in report["suites"][suite]["methods"].items():
            count = row["statuses"]["ok"]
            values = " · ".join(f"{key} {pct(row['metrics'][key])}" for key in keys)
            lines.append(f"| {suite} | {method} | {count}/{count} | {values} |")
    for method, row in mme["methods"].items():
        lines.append(f"| MME | {method} | 2374/2374 | 感知 {row['perception']:.2f} · 认知 {row['cognition']:.2f} · 总分 {row['total']:.2f} |")
    for method, values in report["native_hulluedit"]["methods"].items():
        lines.append(f"| Adversarial 独立原生包装 | {method} | 3000/3000 | F1 {pct(values['metrics']['f1'])} |")
    lines += ["", "表内各组生成失败率均为 0。效率测量另用 32 张图，8 组均为 32/32。成对区间按图像或图对簇重采样 10,000 次，MME 分层指标在每次抽样后按子任务重新计算，见 `stage6-formal/mme-intervals.json`。",
              "", f"本图保护相对 REVIS 公式的 CHAIRi 差值为 {comparison(report, 'chair', 'revis-formula', 'CHAIRi')}。",
              f"评分提交为 `{index['scoring_git_sha']}`。本地 `stage7/provenance.json` 保存各组生成提交、模型、清单与结果 SHA-256。",
              "主表、消融表、原生 HulluEdit 对照、效率表和逐项成对统计均保存于 AutoDL。"]
    return "\n".join(lines) + "\n"


def final_stage7(report, mme, efficiency, cases, index, profile):
    suites = report["suites"]
    chair = suites["chair"]["methods"]
    own, base, revis = (chair[name]["metrics"] for name in ("image-protected", "baseline", "revis-formula"))
    pair = suites["pairs"]["methods"]["image-protected"]["metrics"]
    base_pair = suites["pairs"]["methods"]["baseline"]["metrics"]
    speed = efficiency["methods"]
    author = chair["revis-repo"]["metrics"]
    endings = cases["revis_repo_endings"]
    timings = profile["methods"]["image-protected"]["summary"]
    candidate, normal = timings["candidate"], timings["noncandidate"]
    mme_delta = mme["bootstrap"]["paired_intervals"]["image-protected - baseline"]["total"]
    lines = ["# 阶段 7 · 结论与复现", "", "[正式结果与覆盖率](stage6-final.md) · [复跑命令](../README.md#阶段-6--正式评测)", "",
             f"固定 128 token 时，本图、原模型和 REVIS 公式的 CHAIRi 分别为 {pct(own['CHAIRi'])}、{pct(base['CHAIRi'])} 和 {pct(revis['CHAIRi'])}。本图相对 REVIS 公式的差值为 {comparison(report, 'chair', 'revis-formula', 'CHAIRi')}。实例类别召回分别为 {pct(own['object_recall'])}、{pct(base['object_recall'])} 和 {pct(revis['object_recall'])}。",
             f"本图与原模型的同题图对均对数分别为 {pair['both_correct']}/40 和 {base_pair['both_correct']}/40。MME 总分分别为 {mme['methods']['image-protected']['total']:.2f} 和 {mme['methods']['baseline']['total']:.2f}，差值的 95% 区间为［{mme_delta['percentile_95'][0]:+.2f}，{mme_delta['percentile_95'][1]:+.2f}］。",
             f"相对原模型，CHAIRi 差值为 {comparison(report, 'chair', 'baseline', 'CHAIRi')}。Adversarial 的 F1 差值为 {comparison(report, 'adversarial', 'baseline', 'f1')}。在这些测试中，召回、图对和通用能力的汇总值保持稳定，尚无可靠证据表明本图保护降低了幻觉率。",
             "", "## 仓库版 REVIS 与描述长度", "",
             f"相同的 128 token 上限下，REVIS 仓库版的 CHAIRi 为 {pct(author['CHAIRi'])}，实例类别召回为 {pct(author['object_recall'])}，平均长度为 {author['mean_words']:.2f} 词，原模型为 {base['mean_words']:.2f} 词。{author['images_with_lower_recall']} 张图的实例类别召回下降，{author['images_with_higher_recall']} 张上升。",
             f"仓库版有 {endings['ended']} 条生成了结束符，其中 {endings['earlier_than_baseline']} 条更早结束。{endings['same_prefix_earlier_eos']} 条在结束符之前与原模型的前缀逐 token 相同。幻觉率下降伴随明显的描述缩短和召回损失。仓库版使用作者向量、阈值与全位置 hook，和公式版分开报告。",
             "", "## 长度敏感性", "",
             "| 上限 | 方法 | 平均词数 | CHAIRi | 实例类别召回 | 解码候选位置 | 解码写回 |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for limit in (64, 128, 256):
        for method in ("baseline", "image-protected"):
            entry = chair[method if limit == 128 else f"chair-{limit}-{method}"]
            m, trace = entry["metrics"], entry["trace"]["decode"]
            lines.append(f"| {limit} | {method} | {m['mean_words']:.2f} | {pct(m['CHAIRi'])} | {pct(m['object_recall'])} | {trace['candidate_positions']} | {trace['applied_positions']} |")
    lines += ["", "64 token 时幻觉率和真实物体召回都下降。长度敏感性实验统计实际生成位置，未将复用前缀的耗时计入效率测量。", "", "## 机制对照", ""]
    for suite, metric in (("chair", "CHAIRi"), ("adversarial", "f1"), ("pairs", "both_correct_rate")):
        for method in ("unprotected-min", "mismatch-protected", "random-protected"):
            lines.append(f"- {suite} 的 {metric}，本图相对 `{method}` 为 {comparison(report, suite, method, metric)}。")
    for suite, row in cases["mechanism"].items():
        identical = "、".join(str(row["identical_generated_tokens"][m]) for m in ("unprotected-min", "mismatch-protected", "random-protected"))
        lines.append(f"- {suite} 共 {row['prefill_candidates']} 次首位置触发，四组共同写回 {row['reachable_all']} 次，其中位移范数差在最大范数 10% 以内的有 {row['norm_matched']} 次。相对于无保护、错配图、随机基，本图的整条输出 token 相同数依次为 {identical}，各比较均有 {row['rows']} 条。")
    if all(n == r["rows"] for r in cases["mechanism"].values() for n in r["identical_generated_tokens"].values()):
        lines += ["", "四组在三个测试集上逐 token 一致，未观察到本图基带来的独立行为收益。判断只覆盖本次冻结设置。"]
    lines += ["", "## 约束与实际写回", "", "相同输入的首位置用于检查软预算是否解除了严格限制。之后的位置使用各自的生成轨迹，轨迹计数按各方法的实际写回位置统计。", "",
              "| 子集 | 软预算写回且严格组因视觉预算拒绝 | 对应原本正确后误改 | 同前缀最大投影变化 | 全轨迹写回次数 | 全轨迹最大投影变化 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for suite, values in cases["writebacks"].items():
        maximum = f"{values['max_projection']:.6g}" if values["max_projection"] is not None else "—"
        all_max = f"{values['largest_actual_projection']:.6g}" if values["largest_actual_projection"] is not None else "—"
        regressions = str(values["regressions"])
        lines.append(f"| {suite} | {values['count']} | {regressions} | {maximum} | {values['total_actual_writes']} | {all_max} |")
    lines += ["", f"CHAIR 中，本图组新增幻觉描述 {own['newly_hallucinated_captions']} 条，纠正 {own['corrected_hallucinated_captions']} 条。正式评分对所有接受的本图 FP16 写回逐一核验总位移、视觉投影与边界。",
              "表中 CHAIR 的误改指原先无幻觉、首位置满足上述条件且最终产生幻觉的描述。同一描述还可能经历后续写回，归组无法证明首位置单独导致了误改。",
              "", "## 效率", "",
              f"32 张图的 SVD 中位数为 {1000 * median(efficiency['basis_svd_seconds']):.2f} 毫秒，建基后原模型和本图的首 token 分别为 {1000 * speed['baseline']['ttft_seconds'][0]:.2f} 与 {1000 * speed['image-protected']['ttft_seconds'][0]:.2f} 毫秒，解码中位数分别为 {speed['baseline']['decode_tokens_per_second'][0]:.2f} 与 {speed['image-protected']['decode_tokens_per_second'][0]:.2f} token/s。该测量的在线时间包含投影与模型前向，实验记录了各自的触发次数和候选不可达率。", "",
              f"另用相同 32 张图回放，逐项执行 CUDA 同步并验证 token 和干预轨迹。首位置和解码位置扣除控制器后的其余前向中位数各为 {1000 * timings['prefill']['other_forward']:.2f} 和 {1000 * timings['decode']['other_forward']:.2f} 毫秒。{normal['n']} 个普通位置的控制器中位数为 {1000 * normal['controller']:.3f} 毫秒，{candidate['n']} 个候选位置为 {1000 * candidate['controller']:.3f} 毫秒，其中求解中位数 {1000 * candidate['solver']:.3f} 毫秒，写回审计 {1000 * candidate['audit']:.3f} 毫秒。未进入审计的候选按零计。",
              "前向占每步耗时的大部分。建基成本按图发生，在线求解集中于触发位置。控制器含门控、子空间求解和审计，其余前向包含状态拷贝和 hook 的其他操作。分项计时含额外同步开销，各项中位数不能直接相加。", "",
              "## 逐样本案例", ""]
    for row in cases["caption_events"]:
        change = "消除" if row["change"] == "corrected" else "新增"
        labels = "、".join(row["invalid_before"] or row["invalid_after"])
        lines.append(f"- 本图保护在 `{row['id']}` 的描述中{change}了标注未支持的类别 `{labels}`。")
    for name, item in cases["writebacks"].items():
        for event in item["examples"][:1]:
            lines.append(f"- {name} 的 `{event['id']}` 因严格视觉预算拒绝，软预算接受后的投影变化为 {event['soft']['visual_projection_change']:.6g}。")
    lines += ["", "以下计数以方法和问题为单位。漏报与未触发同时出现只能说明门控未能纠正这次错误，无法据此断言放宽门控会纠正错误。", ""]
    for name, values in cases["examples"].items():
        lines.append(f"- {name} 共 {values['count']} 条。" + " ".join(
            f"`{row['id']}` 标注 `{row['label']}`，原模型 `{row['before']}`，`{row['method']}` 输出 `{row['after']}`。"
            for row in values["rows"]))
    lines += ["", "| 图对 | 问题 | 图像 | 标注 | 原模型 | 本图保护 | 严格保护 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in cases["pairs"]:
        lines.append(f"| {row['pair_id']} | {row['question']} | {row['image_id']} | {row['label']} | {row['before']} | {row['after']} | {row['strict']} |")
    lines += ["", "本地 `stage7/cases.json` 保留案例的原始预测、写回事件和拒绝原因，`stage7/provenance.json` 将每张评分表关联到实际生成提交、checkpoint、清单与逐样本文件哈希。",
              f"正式评分提交为 `{index['scoring_git_sha']}`。阶段 5 的图像证据特异性判据未通过，本阶段沿用单模型实验范围。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True, help="Directory containing the stage6 run directories")
    parser.add_argument("--stage2-dir", type=Path, help="Stage 2 inputs for the generation config")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--stage", choices=("6", "7"), required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    report, mme, efficiency, index = verify(root)
    if args.stage == "6":
        text = final_stage6(report, mme, index)
    else:
        path = root / "stage7/profile.json"
        profile = load_json(path)
        if (profile["settings"] != efficiency["settings"] or profile["signature"]["git_dirty"]
                or profile["signature"]["manifest_sha256"] != efficiency["signature"]["manifest_sha256"]):
            raise ValueError("Profiling did not use the efficiency sample.")
        for name in ("baseline", "image-protected"):
            if profile["methods"][name]["source_sha256"] != index["efficiency_rows_sha256"][name]:
                raise ValueError(f"Profiling observations changed for {name}.")
        index["profile"] = {"path": str(path), "sha256": sha256(path), "signature": profile["signature"]}
        cases = case_report(report)
        inputs = load_json((args.stage2_dir or root / "stage2-coco-llava") / "inputs.json")
        if inputs["model"] != report["model"]:
            raise ValueError("Caption ending check must use the original checkpoint.")
        generation = Path(inputs["model_dir"]) / "generation_config.json"
        cases["revis_repo_endings"] = caption_endings(report["suites"]["chair"]["methods"],
                                                     load_json(generation)["eos_token_id"])
        index["generation_config_sha256"] = sha256(generation)
        save_json(root / "stage7/cases.json", cases)
        text = final_stage7(report, mme, efficiency, cases, index, profile)
    save_json(root / "stage7/provenance.json", index)
    atomic_write(args.receipt, text)


if __name__ == "__main__":
    main()
