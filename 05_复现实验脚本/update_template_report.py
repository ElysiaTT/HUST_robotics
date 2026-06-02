import csv
import shutil
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parent
WORD_DIR = ROOT / "word报告"
TEMPLATE = WORD_DIR / "实验报告模板.docx"
OUT = WORD_DIR / "智能机器人实验报告_按旧模板格式.docx"


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}"


def set_run_font(run, size=10.5, bold=None):
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def set_para_text(paragraph, text):
    paragraph.text = ""
    run = paragraph.add_run(text)
    set_run_font(run)


def set_cell(cell, text, bold=False):
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(str(text))
    set_run_font(run, size=9.5, bold=bold)


def reset_table(table, rows):
    while len(table.rows) < len(rows):
        table.add_row()
    for r_idx, row in enumerate(rows):
        if r_idx == 0 and len(row) > 1 and all(not str(x) for x in row[1:]):
            set_cell(table.rows[r_idx].cells[0], row[0], bold=True)
            continue
        while len(table.rows[r_idx].cells) < len(row):
            break
        for c_idx, text in enumerate(row):
            set_cell(table.rows[r_idx].cells[c_idx], text, bold=(r_idx <= 1))
        for c_idx in range(len(row), len(table.rows[r_idx].cells)):
            set_cell(table.rows[r_idx].cells[c_idx], "")


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def row_for(rows, **kwargs):
    for row in rows:
        if all(str(row[k]) == str(v) for k, v in kwargs.items()):
            return row
    raise KeyError(kwargs)


def insert_paragraph_after(paragraph, text="", style=None):
    new_p = paragraph.insert_paragraph_before("")
    paragraph._p.addnext(new_p._p)
    if style:
        new_p.style = style
    set_para_text(new_p, text)
    return new_p


def add_paragraph_after_element(document, element, text="", style=None):
    paragraph = document.add_paragraph()
    if style:
        paragraph.style = style
    set_para_text(paragraph, text)
    element.addnext(paragraph._p)
    return paragraph._p


def add_table_after_element(document, element, rows):
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    reset_table(table, rows)
    element.addnext(table._tbl)
    return table._tbl


def add_picture_after_element(document, element, caption, image_path):
    cap = document.add_paragraph()
    cap.style = "figcap"
    set_para_text(cap, caption)
    element.addnext(cap._p)
    pic = document.add_paragraph()
    pic.alignment = 1
    run = pic.add_run()
    run.add_picture(str(image_path), width=Inches(5.5))
    cap._p.addnext(pic._p)
    return pic._p


def paragraph_has_picture(paragraph):
    return any(run._element.xpath(".//w:drawing") for run in paragraph.runs)


def delete_paragraph(paragraph):
    element = paragraph._element
    element.getparent().remove(element)
    paragraph._p = paragraph._element = None


def set_picture(paragraph, image_path, width=5.5):
    paragraph.text = ""
    paragraph.alignment = 1
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(width))


def replace_figure_by_caption(doc, caption_prefix, new_caption, image_path, prefer_previous=False):
    paragraphs = list(doc.paragraphs)
    for idx, p in enumerate(paragraphs):
        if p.text.strip().startswith(caption_prefix):
            set_para_text(p, new_caption)
            candidates = []
            if prefer_previous:
                if idx > 0:
                    candidates.append(paragraphs[idx - 1])
                if idx + 1 < len(paragraphs):
                    candidates.append(paragraphs[idx + 1])
            else:
                if idx + 1 < len(paragraphs):
                    candidates.append(paragraphs[idx + 1])
                if idx > 0:
                    candidates.append(paragraphs[idx - 1])
            for candidate in candidates:
                if paragraph_has_picture(candidate):
                    set_picture(candidate, image_path)
                    return True
            pic = doc.add_paragraph()
            set_picture(pic, image_path)
            p._p.addnext(pic._p)
            return True
    return False


def remove_figure_by_caption(doc, caption_prefix):
    paragraphs = list(doc.paragraphs)
    for idx, p in enumerate(paragraphs):
        if p.text.strip().startswith(caption_prefix):
            neighbors = []
            if idx > 0:
                neighbors.append(paragraphs[idx - 1])
            if idx + 1 < len(paragraphs):
                neighbors.append(paragraphs[idx + 1])
            for neighbor in neighbors:
                if paragraph_has_picture(neighbor):
                    delete_paragraph(neighbor)
                    break
            delete_paragraph(p)
            return True
    return False


def insert_pictures_after_paragraph(doc, paragraph_prefix, items):
    for p in doc.paragraphs:
        if p.text.strip().startswith(paragraph_prefix):
            element = p._p
            for caption, image_path in items:
                element = add_picture_after_element(doc, element, caption, image_path)
            return True
    return False


def insert_table_after(paragraph, rows):
    document = paragraph.part.document
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    reset_table(table, rows)
    paragraph._p.addnext(table._tbl)
    return table


def insert_picture_after(paragraph, caption, image_path):
    cap = insert_paragraph_after(paragraph, caption, style="figcap")
    pic = insert_paragraph_after(cap, "")
    pic.alignment = 1
    run = pic.add_run()
    run.add_picture(str(image_path), width=Inches(5.5))
    return pic


def update():
    shutil.copyfile(TEMPLATE, OUT)
    doc = Document(OUT)

    # Cover title.
    for p in doc.paragraphs:
        if p.text.strip() == "Xxxx课程实验报告":
            set_para_text(p, "智能机器人实验报告")
            for run in p.runs:
                set_run_font(run, size=22, bold=True)
            break

    hw1 = read_csv(ROOT / "实验结果" / "hw1_summary.csv")
    slam = read_csv(ROOT / "实验结果" / "hw2_ekf_slam_summary.csv")
    rrt = read_csv(ROOT / "实验结果" / "hw2_rrt_summary.csv")
    smooth = read_csv(ROOT / "实验结果" / "hw2_rrt_smoothing_summary.csv")
    learned_pf = read_csv(ROOT / "实验结果" / "hw1_learned_pf_50000_summary.csv")

    # Table 1-1 default single-run values.
    reset_table(
        doc.tables[2],
        [
            ["表1-1 默认参数下 EKF 与 PF 单次运行结果", "", "", "", ""],
            ["算法", "随机种子", "平均位置误差", "平均 Mahalanobis 误差", "ANEES"],
            ["EKF", "1", "5.740", "2.306", "0.769"],
            ["PF", "1", "7.446", "7.018", "2.339"],
        ],
    )

    # Table 1-2 matched noise.
    factors = ["0.015625", "0.0625", "0.25", "1.0", "4.0", "16.0", "64.0"]
    matched_rows = [["表1-2 matched_noise 实验汇总（10次运行均值）", "", "", "", ""],
                    ["r", "EKF位置误差", "EKF ANEES", "PF位置误差", "PF ANEES"]]
    for f in factors:
        ekf = row_for(hw1, experiment="matched_noise", filter="ekf", data_factor=f, filter_factor=f)
        pf = row_for(hw1, experiment="matched_noise", filter="pf", data_factor=f, filter_factor=f, num_particles="100")
        matched_rows.append([f, fmt(ekf["mean_position_error"]), fmt(ekf["mean_anees"]), fmt(pf["mean_position_error"]), fmt(pf["mean_anees"])])
    reset_table(doc.tables[3], matched_rows)

    # Table 1-3 filter-only.
    filter_rows = [["表1-3 filter_noise_only 实验汇总（10次运行均值）", "", "", "", ""],
                   ["滤波器噪声因子", "EKF位置误差", "EKF ANEES", "PF位置误差", "PF ANEES"]]
    for f in factors:
        ekf = row_for(hw1, experiment="filter_noise_only", filter="ekf", data_factor="1.0", filter_factor=f)
        pf = row_for(hw1, experiment="filter_noise_only", filter="pf", data_factor="1.0", filter_factor=f, num_particles="100")
        filter_rows.append([f, fmt(ekf["mean_position_error"]), fmt(ekf["mean_anees"]), fmt(pf["mean_position_error"]), f"{float(pf['mean_anees']):.3g}"])
    reset_table(doc.tables[4], filter_rows)

    # Table 1-4 PF particles: best by mean position error.
    particle_rows = [["表1-4 PF 粒子数量实验中的最佳位置误差", "", "", "", ""],
                     ["粒子数", "最佳噪声因子", "最低平均位置误差", "位置误差标准差", "对应 ANEES"]]
    for n in ["20", "50", "500"]:
        sub = [r for r in hw1 if r["experiment"] == "pf_particles_filter_noise" and r["num_particles"] == n]
        best = min(sub, key=lambda r: float(r["mean_position_error"]))
        particle_rows.append([n, best["filter_factor"], fmt(best["mean_position_error"]), fmt(best["std_position_error"]), fmt(best["mean_anees"])])
    reset_table(doc.tables[5], particle_rows)

    # Table 1-5 learning observation models.
    reset_table(
        doc.tables[6],
        [
            ["表1-5 学习型观测模型训练结果", "", "", "", ""],
            ["训练设置", "监督模式", "测试平均角度误差", "测试误差标准差", "checkpoint"],
            ["10000/1000, 10 epoch", "phi", "0.3576", "0.4298", "checkpoint_phi.pt"],
            ["10000/1000, 10 epoch", "xy", "0.1000", "0.0905", "checkpoint_xy.pt"],
            ["10000/1000, 52 epoch", "xy", "0.0641", "0.0686", "checkpoint_xy_best_10000_80.pt"],
            ["50000/5000, 80 epoch", "xy", "0.0403", "0.0695", "checkpoint_xy_best_50000.pt"],
        ],
    )

    # Table 1-6 learned PF.
    pf_rows = [["表1-6 将最佳 xy 观测模型集成到 PF 后的5次运行结果", "", ""],
               ["随机种子", "平均位置误差", "ANEES"]]
    for r in learned_pf:
        pf_rows.append([r["seed"], fmt(r["position_error"]), fmt(r["anees"])])
    reset_table(doc.tables[7], pf_rows)

    # SLAM tables.
    matched = [r for r in slam if r["experiment"] == "matched_data_filter"]
    reset_table(
        doc.tables[8],
        [["因子", "轨迹误差均值", "轨迹误差标准差", "地图误差均值", "地图误差标准差"]]
        + [[r["data_factor"], fmt(r["mean_traj_error"]), fmt(r["std_traj_error"]), fmt(r["mean_map_error"]), fmt(r["std_map_error"])] for r in matched],
    )
    grid = [r for r in slam if r["experiment"] == "motion_observation_grid"]
    reset_table(
        doc.tables[9],
        [["motion", "observation", "轨迹误差均值", "轨迹误差标准差", "地图误差均值", "地图误差标准差"]]
        + [[r["motion_factor"], r["observation_factor"], fmt(r["mean_traj_error"]), fmt(r["std_traj_error"]), fmt(r["mean_map_error"]), fmt(r["std_map_error"])] for r in grid],
    )

    # RRT table.
    rrt_rows = [["目标偏置", "eta", "代价均值", "代价标准差", "时间均值/s", "时间标准差/s"]]
    for r in rrt:
        rrt_rows.append([r["bias"], r["eta"], fmt(r["mean_cost"]), fmt(r["std_cost"]), fmt(r["mean_time"]), fmt(r["std_time"])])
    reset_table(doc.tables[10], rrt_rows)

    # Replace outdated paragraphs in learning and RRT sections.
    replacements = {
        "xy 模式明显优于 phi 模式。主要原因是角度具有周期性": (
            "xy 模式明显优于 phi 模式。主要原因是角度具有周期性，直接用 MSE 回归 phi 会在 pi 与 -pi 附近产生不连续损失；"
            "而 cos/sin 表达把角度映射到单位圆上，目标空间连续，更适合神经网络回归。基础 10000/1000 数据集在延长训练并降低学习率后达到 0.0641 rad；"
            "进一步扩大到 50000/5000 后达到 0.0403 rad，超过课程给出的 0.07 rad 参考标准。"
        ),
        "集成实验的位置误差显著高于解析观测模型": (
            "使用 50000/5000 加强训练得到的最佳 xy checkpoint 集成到 PF 后，5 个随机种子的平均位置误差为 11.4391±4.9245。"
            "与早期 checkpoint 相比，位置误差显著下降，说明视觉观测模型精度提升能够直接改善 PF 定位效果；但部分种子下 ANEES 仍偏大，说明粒子退化和学习观测误差仍会影响一致性。"
        ),
        "学习模型精度问题：直接预测角度的损失受周期不连续影响较大": (
            "学习模型精度问题：直接预测角度的损失受周期不连续影响较大，xy 模式明显改善。10000/1000 数据集在 20 epoch 附近未稳定达到 0.07，"
            "延长到 52 epoch 并触发学习率衰减后达到 0.0641；扩大到 50000/5000 并训练 80 epoch 后进一步达到 0.0403。"
        ),
        "本实验完成了 EKF、PF 和学习型观测模型的核心实现": (
            "本实验完成了 EKF、PF 和学习型观测模型的核心实现，并通过多组实验比较了它们在不同噪声条件下的表现。EKF 在默认解析观测模型下表现稳定；"
            "PF 对粒子数量和噪声假设更敏感。学习型观测模型方面，xy 监督优于直接角度监督，10000/1000 延长训练可达到 0.0641 rad，"
            "50000/5000 加强训练可达到 0.0403 rad，满足并超过参考标准。"
        ),
        "四组设置的平均路径代价差异不大": (
            "四组设置的平均路径代价差异不大，eta=1.0 的成功率高于 eta=0.5，平均规划时间也更稳定。"
            "目标偏置从 5% 提升到 20% 会更频繁采样目标点，部分情况下可以降低路径成本，但在障碍物附近也可能因直连方向受阻而增加耗时。"
        ),
        "从树结构可以看出，eta=1.0 时树的边更长": (
            "从树结构可以看出，eta=1.0 时树的边更长，能够更快覆盖构型空间，但最终路径可能较粗糙。"
            "随后加入 shortcut smoothing：随机选择路径中两个非相邻节点，若可无碰撞直连则删除中间节点。"
            "在 bias=0.05, eta=1.0 下，平均路径成本从 141.49 降到 104.24，下降约 26.37%。"
        ),
        "本实验完成了 EKF-SLAM 和 RRT 两部分核心实现": (
            "本实验完成了 EKF-SLAM 和 RRT 两部分核心实现，并按要求完成参数扫描、树结构可视化和 shortcut smoothing。"
            "EKF-SLAM 实验表明噪声越大，轨迹和地图误差越高；RRT 实验表明采样偏置和步长需要结合障碍物分布调节。"
            "Shortcut smoothing 能显著减少冗余节点并降低路径成本。实验说明概要中提到 3D Fetch 机械臂，"
            "但后续具体步骤和 starter code 均围绕 2DOF planar robot 展开；经向老师确认，Fetch RRT 本次不需要完成。"
        ),
    }
    for p in doc.paragraphs:
        stripped = p.text.strip()
        for prefix, text in replacements.items():
            if stripped.startswith(prefix):
                set_para_text(p, text)

    # Replace stale figures from the old report with the latest generated images.
    insert_pictures_after_paragraph(
        doc,
        "默认参数下，EKF 的平均位置误差",
        [
            ("图1-1 默认参数下 EKF 真实轨迹、无噪声轨迹与估计轨迹", ROOT / "实验结果" / "hw1_ekf_trajectory.png"),
            ("图1-2 默认参数下 PF 真实轨迹、无噪声轨迹与估计轨迹", ROOT / "实验结果" / "hw1_pf_trajectory.png"),
        ],
    )
    insert_pictures_after_paragraph(
        doc,
        "固定数据噪声为默认值后",
        [
            ("图1-5 EKF 仅改变滤波器噪声假设时的位置误差", ROOT / "实验结果" / "hw1_ekf_filter_only_position.png"),
            ("图1-6 EKF 仅改变滤波器噪声假设时的 ANEES", ROOT / "实验结果" / "hw1_ekf_filter_only_anees.png"),
            ("图1-7 PF 仅改变滤波器噪声假设时的位置误差", ROOT / "实验结果" / "hw1_pf_filter_only_position.png"),
            ("图1-8 PF 仅改变滤波器噪声假设时的 ANEES", ROOT / "实验结果" / "hw1_pf_filter_only_anees.png"),
        ],
    )
    insert_pictures_after_paragraph(
        doc,
        "粒子数量从 20 增加到 500 后",
        [
            ("图1-10 PF 不同粒子数下的位置误差对比", ROOT / "实验结果" / "hw1_pf_particles_position.png"),
            ("图1-11 PF 不同粒子数下的 ANEES 对比", ROOT / "实验结果" / "hw1_pf_particles_anees.png"),
            ("图1-12 PF 20 粒子时的位置误差与 ANEES", ROOT / "实验结果" / "hw1_pf_particles_20_separate.png"),
            ("图1-13 PF 50 粒子时的位置误差与 ANEES", ROOT / "实验结果" / "hw1_pf_particles_50_separate.png"),
            ("图1-14 PF 500 粒子时的位置误差与 ANEES", ROOT / "实验结果" / "hw1_pf_particles_500_separate.png"),
        ],
    )
    replace_figure_by_caption(
        doc,
        "图1-1 matched_noise",
        "图1-3 作业1不同噪声设置下位置误差",
        ROOT / "实验结果" / "hw1_position_error.png",
    )
    replace_figure_by_caption(
        doc,
        "图1-2 filter_noise_only",
        "图1-4 作业1不同噪声设置下 ANEES",
        ROOT / "实验结果" / "hw1_anees.png",
    )
    replace_figure_by_caption(
        doc,
        "图1-3 PF 粒子数量",
        "图1-9 PF 粒子数量与噪声因子实验结果",
        ROOT / "实验结果" / "hw1_pf_particles.png",
    )
    replace_figure_by_caption(
        doc,
        "图1 默认参数下真实轨迹",
        "图2-1 默认参数下真实轨迹、EKF-SLAM 估计轨迹与路标估计",
        ROOT / "实验结果" / "hw2_slam_trajectory_map.png",
    )
    replace_figure_by_caption(
        doc,
        "图2 matched noise",
        "图2-2 EKF-SLAM 噪声因子对轨迹误差和地图误差的影响",
        ROOT / "实验结果" / "hw2_slam_noise.png",
    )
    remove_figure_by_caption(doc, "图3 不同 motion/observation")
    remove_figure_by_caption(doc, "图4 不同 motion/observation")
    replace_figure_by_caption(
        doc,
        "图5 RRT 路径代价",
        "图2-3 RRT 路径成本统计",
        ROOT / "实验结果" / "hw2_rrt_cost.png",
    )
    replace_figure_by_caption(
        doc,
        "图6 bias=0.05",
        "图2-4 bias=0.05, eta=1.0 的 RRT 树与路径",
        ROOT / "实验结果" / "hw2_rrt_tree_bias_0p05_eta_1p0.png",
        prefer_previous=True,
    )
    replace_figure_by_caption(
        doc,
        "图7 bias=0.20",
        "图2-5 bias=0.20, eta=1.0 的 RRT 树与路径",
        ROOT / "实验结果" / "hw2_rrt_tree_bias_0p2_eta_1p0.png",
        prefer_previous=True,
    )
    replace_figure_by_caption(
        doc,
        "图8 bias=0.05",
        "图2-6 bias=0.05, eta=0.5 的 RRT 树与路径",
        ROOT / "实验结果" / "hw2_rrt_tree_bias_0p05_eta_0p5.png",
        prefer_previous=True,
    )
    replace_figure_by_caption(
        doc,
        "图9 bias=0.20",
        "图2-7 bias=0.20, eta=0.5 的 RRT 树与路径",
        ROOT / "实验结果" / "hw2_rrt_tree_bias_0p2_eta_0p5.png",
        prefer_previous=True,
    )

    # Insert smoothing table and figure after RRT tree analysis.
    target = None
    for p in doc.paragraphs:
        if p.text.strip().startswith("从树结构可以看出"):
            target = p
            break
    if target is not None:
        rows_by_key = {}
        for key in [("0.05", "1.0"), ("0.2", "1.0")]:
            sub = [r for r in smooth if r["bias"] == key[0] and r["eta"] == key[1]]
            raw = sum(float(r["raw_cost"]) for r in sub) / len(sub)
            sm = sum(float(r["smooth_cost"]) for r in sub) / len(sub)
            rn = sum(float(r["raw_nodes"]) for r in sub) / len(sub)
            sn = sum(float(r["smooth_nodes"]) for r in sub) / len(sub)
            red = sum(float(r["cost_reduction_percent"]) for r in sub) / len(sub)
            rows_by_key[key] = [key[0], key[1], fmt(raw), fmt(sm), fmt(rn, 1), fmt(sn, 1), f"{red:.2f}%"]
        element = target._p
        element = add_paragraph_after_element(doc, element, "2.5.6 RRT shortcut smoothing")
        element = add_paragraph_after_element(doc, element, "表2-4 RRT shortcut smoothing 前后路径成本对比（5次运行）")
        element = add_table_after_element(
            doc,
            element,
            [["bias", "eta", "原始成本", "平滑后成本", "原始节点数", "平滑后节点数", "成本下降"]]
            + [rows_by_key[("0.05", "1.0")], rows_by_key[("0.2", "1.0")]],
        )
        add_picture_after_element(doc, element, "图2-8 RRT shortcut smoothing 成本对比", ROOT / "实验结果" / "hw2_rrt_smoothing_cost.png")

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    update()
