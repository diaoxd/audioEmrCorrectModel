#!/usr/bin/env python3
"""Generate a filled Word document from the day surgery template."""
import re
from docx import Document

# Load template
template_path = "/Users/diaoxiaodong/Desktop/JSRT LLM/日间手术入出院记录模版.docx"
doc = Document(template_path)

# ── Data to fill ──────────────────────────────────────────
data = {
    "{科室}": "眼科",
    "{床号}": "15",
    "{住院 ID}": "OPH20240603",
    "{住院号}": "20240601003",
    "{姓名}": "张明德",
    "{出生地}": "湖北省武汉市",
    "{性别}": "男",
    "{记录时间}": "2024年6月3日 17:00",
    "{年龄}": "70岁",
    "{病史陈述者}": "患者本人",
    "{可靠程度}": "可靠",
    "{婚姻状况}": "已婚",
    "{入院时间}": "2024年6月3日 09:15",
    "{职业}": "退休",

    # 主诉
    "{主诉}": "右眼渐进性视物模糊2年。",

    # 现病史
    "{现病史}": (
        "患者约2年前无明显诱因下自觉右眼视物模糊，呈渐进性加重，"
        "无眼红眼痛，无畏光流泪，无头痛恶心呕吐，戴镜后视力无明显提高。"
        '曾于我院门诊就诊，诊断为“右眼年龄相关性白内障”，未予特殊治疗。'
        "近半年来呈进行性加重，已影响看电视及夜间出行。"
        '今来我院门诊复查，经检查拟诊为“右眼年龄相关性白内障”，'
        "为求进一步手术治疗收入日间病区。"
        "发病以来精神食欲可，睡眠可，二便正常。"
        "患者既往有原发性高血压史约9年，现口服氨氯地平5mg qd，"
        "血压控制可（约130/80mmHg）。否认糖尿病史。"
    ),

    # 既往史
    "{三高病史描述}": "高血压史已在现病史末段记录，否认糖尿病、冠心病史。",
    "{手术外伤史描述}": "约38年前因阑尾炎行阑尾切除术（具体时间不详）。",
    "{传染病史描述}": "无。",
    "{输血史描述}": "无。",
    "{过敏史描述}": "磺胺类药物过敏，表现为皮疹。",
    "{其他既往史}": "无特殊。",
    "{个人史}": "有吸烟史，已戒10年；否认饮酒史。",
    "{家族史}": "父亲有高血压史。",
    "{婚育史}": "已婚，育有1子1女。",
    "{月经史}": "不适用（男性）。",

    # 体格检查
    "{体温}": "36.5",
    "{脉搏}": "72",
    "{呼吸}": "18",
    "{血压}": "132/80",
    "{头颅颈部情况}": "无异常。",
    "{心肺情况}": "无异常。",
    "{腹部情况}": "无异常。",

    # 专科检查
    "{专科检查}": (
        "右眼(OD)：裸眼远视力0.06，矫正远视力0.08（不提高），近视力J6；"
        "眼压15.2mmHg；眼睑无红肿，无内外翻；泪道冲洗通畅；"
        "结膜无充血；巩膜正常，瓷白色；角膜透明，无KP；"
        "角膜内皮计数2450/mm²；前房深度正常（轴深约3CT），房水闪辉(－)；"
        "虹膜正常，纹理清晰；瞳孔圆，居中，约3mm，直接及间接对光反射灵敏；"
        "晶状体混浊，LOCS: C3N3P1（核呈黄褐色，皮质楔形混浊累及瞳孔区）；"
        "玻璃体透明；视盘色红界清，C/D≈0.3；血管走行正常，A:V≈2:3；"
        "黄斑中心凹反光存，未见水肿、渗出、出血；周边视网膜正常。"
        "\n"
        "左眼(OS)：裸眼远视力0.6，矫正远视力0.8（+1.50DS），近视力J2；"
        "眼压16.1mmHg；眼睑无红肿；泪道冲洗通畅；"
        "结膜无充血；巩膜正常；角膜透明，无KP；"
        "角膜内皮计数2520/mm²；前房深度正常，房水闪辉(－)；"
        "虹膜正常；瞳孔圆，居中，约3mm，对光反射灵敏；"
        "晶状体尚透明，LOCS: C1N1P0；玻璃体透明；"
        "视盘色红界清，C/D≈0.3；血管走行正常，A:V≈2:3；"
        "黄斑中心凹反光存，未见异常；周边视网膜正常。"
        "\n"
        "白内障专病补充：IOL度数测算 OD +20.50D；角膜曲率 OD 44.25D@178°；"
        "眼轴 OD 23.45mm。B超：双眼玻璃体透明，视网膜在位。"
    ),

    # 辅助检查
    "{辅助检查}": (
        "血常规：未见明显异常。凝血功能：未见明显异常。"
        "传染病筛查：乙肝表面抗原(－)、丙肝抗体(－)、HIV抗体(－)、梅毒抗体(－)。"
        "心电图：窦性心律，正常心电图。胸片：未见明显异常。"
        "OCT（黄斑）：双眼黄斑区未见明显异常。"
        "角膜内皮镜：OD 2450/mm²，OS 2520/mm²。"
        "IOL Master：OD +20.50D，眼轴23.45mm。"
    ),

    # 入院诊断
    "{入院诊断 1}": "右眼年龄相关性白内障（未熟期）",
    "{入院诊断}": "原发性高血压（1级）",

    # 诊疗经过
    "{诊疗经过}": (
        "患者于2024年6月3日09:15入院，入院后完善相关检查"
        "（血常规、凝血功能、传染病筛查、心电图、胸片、IOL Master、角膜内皮镜等），"
        "排除手术禁忌，诊断明确，无手术禁忌证。"
        '于当日14:00在表面麻醉下行“右眼白内障超声乳化吸除+人工晶体一期置入术”，'
        "植入+20.50D后房型折叠式人工晶体一枚，手术顺利。"
        "术中植入人工晶体于囊袋内，位置正位，切口自行闭合。"
        "术后安返病房，生命体征平稳，无特殊不适，病情稳定，予安排出院。"
    ),

    # 出院情况
    "{出院情况}": (
        "生命体征：T 36.6℃ P 74次/分 R 18次/分 BP 128/78mmHg。"
        "意识状态：清醒。一般情况：良好。无特殊不适主诉。"
        "右眼(OD)：敷料干洁在位，无渗血渗液；眼睑无水肿；结膜轻度充血；"
        "角膜透明，无水肿；前房形成良好，Tyndall(－)；"
        "人工晶体正位，囊袋内；眼压Tn（15.0mmHg）。"
        "左眼(OS)：同术前。"
        "PADS评分：10分（≥9分可离院）。疼痛评分VAS：0分（无痛）。活动能力：正常。"
    ),

    # 出院医嘱
    "{药品名称 1}": "妥布霉素地塞米松滴眼液（典必殊）",
    "{用药途径 1}": "点右眼",
    "{用法用量 1}": "每次1滴，每日4次，",
    "{药品名称 2}": "普拉洛芬滴眼液（普南扑灵）",
    "{用药途径 2}": "点右眼",
    "{用法用量 2}": "每次1滴，每日4次，",
    "{药品名称 3}": "妥布霉素地塞米松眼膏（典必殊眼膏）",
    "{用药途径 3}": "点右眼",
    "{用法用量 3}": "每次适量，每晚睡前1次，",
    "{注意事项}": (
        "①保持术眼清洁，术后7天内术眼避免进水；"
        "②避免揉眼及按压眼球；③术后1周内避免重体力劳动及剧烈运动；"
        "④术后佩戴防护眼罩7天（夜间建议佩戴）；"
        "⑤术后3天内避免长时间低头、弯腰；"
        "⑥术后视力波动属正常恢复过程，通常1-3月稳定；"
        "⑦如出现眼痛加剧、视力突然下降、分泌物增多等异常情况，"
        "请及时来院就诊，联系电话：027-XXXXXXXX"
    ),
    "{复诊时间及要求}": (
        "术后第2天（2024年6月5日）及术后1周（2024年6月10日），"
        "门诊眼科复查。后续复查：术后1月、3月。约定配镜时间：术后约1月。"
    ),

    "{医师签名}": "王建国",
    "{签名时间}": "2024年6月3日 17:00",
}


def replace_in_run(run, mapping):
    """Replace ALL template vars found in a run's text."""
    text = run.text
    for var, val in mapping.items():
        if var in text:
            text = text.replace(var, val)
    run.text = text


# ── 1. Replace in paragraphs ──────────────────────────────
for p in doc.paragraphs:
    for r in p.runs:
        replace_in_run(r, data)

# ── 2. Replace in tables ──────────────────────────────────
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    replace_in_run(r, data)

# ── 3. Fix split variables ────────────────────────────────
def fix_split_vars(doc):
    """Merge runs containing split template variables and replace them."""
    for p in doc.paragraphs:
        full_text = p.text
        if "{出院诊断" in full_text:
            merged = "".join(r.text for r in p.runs)
            merged = merged.replace("{出院诊断1 }", "右眼年龄相关性白内障（术后状态）")
            merged = merged.replace("{出院诊断2 }", "原发性高血压（1级）")
            merged = merged.replace("{出院诊断 }", "")
            # Remove trailing empty diagnosis number
            merged = re.sub(r'，\d+、\s*$', '', merged)
            if p.runs:
                p.runs[0].text = merged
                for r in p.runs[1:]:
                    r.text = ""

    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    full_text = p.text
                    if "{出院诊断" in full_text:
                        merged = "".join(r.text for r in p.runs)
                        merged = merged.replace("{出院诊断1 }", "右眼年龄相关性白内障（术后状态）")
                        merged = merged.replace("{出院诊断2 }", "原发性高血压（1级）")
                        merged = merged.replace("{出院诊断 }", "")
                        merged = re.sub(r'，\d+、\s*$', '', merged)
                        if p.runs:
                            p.runs[0].text = merged
                            for r in p.runs[1:]:
                                r.text = ""

fix_split_vars(doc)


# ── 3.5. Cleanup: remove excess diagnosis numbers ─────────
# The template has ，3、{入院诊断} but we only have 2 diagnoses
def cleanup_excess_diagnosis(doc):
    """Remove extra diagnosis placeholders that weren't filled."""
    for p in doc.paragraphs:
        full = p.text
        # Fix 入院诊断: remove the 3rd duplicate
        # Pattern: "2、原发性高血压（1级），3、原发性高血压（1级）"
        # Should be: "2、原发性高血压（1级）"
        new_text = full.replace(
            "，3、原发性高血压（1级）",
            ""
        )
        # Also clean up empty "，3、" in 出院诊断
        new_text = new_text.replace(
            "，3、",
            ""
        )
        if new_text != full and p.runs:
            # Find and fix in merged runs
            merged = "".join(r.text for r in p.runs)
            merged = merged.replace(
                "，3、原发性高血压（1级）",
                ""
            )
            p.runs[0].text = merged
            for r in p.runs[1:]:
                r.text = ""

cleanup_excess_diagnosis(doc)


# ── 4. Checkbox handling ──────────────────────────────────
def apply_checkboxes_to_paragraph(p, replacements):
    """Apply checkbox replacements to a paragraph by merging runs, replacing, rewriting."""
    old_text = "".join(r.text for r in p.runs)
    new_text = old_text
    for old, new in replacements:
        new_text = new_text.replace(old, new)
    if new_text != old_text:
        if p.runs:
            p.runs[0].text = new_text
            for r in p.runs[1:]:
                r.text = ""

checkbox_rules = [
    # 既往史 section
    ("□良好　□一般　□差", "□良好　☑一般　□差"),
    ("□无糖尿病高血压冠心病史　□有糖尿病高血压冠心病史",
     "□无糖尿病高血压冠心病史　☑有糖尿病高血压冠心病史"),
    ("□无手术外伤史　□有手术外伤史",
     "□无手术外伤史　☑有手术外伤史"),
    ("□无传染病史　□有传染病史",
     "☑无传染病史　□有传染病史"),
    ("□无输血史　□有输血史",
     "☑无输血史　□有输血史"),
    ("□无药物及食物过敏史　□有药物及食物过敏史",
     "□无药物及食物过敏史　☑有药物及食物过敏史"),
    # 个人史
    ("个人史：□无特殊　□有特殊 描述",
     "个人史：□无特殊　☑有特殊 描述"),
    # 家族史
    ("家族史：□无特殊　□有特殊 描述",
     "家族史：□无特殊　☑有特殊 描述"),
    # 婚育史
    ("婚育史：□无特殊　□有特殊 描述",
     "婚育史：□无特殊　☑有特殊 描述"),
    # 月经史
    ("月经史：□无特殊　□有特殊 描述",
     "月经史：☑无特殊　□有特殊 描述"),
    # 体格检查
    ("头颅颈部：□无异常 □异常 描述",
     "头颅颈部：☑无异常 □异常 描述"),
    ("心　　肺：□无异常 □异常 描述",
     "心　　肺：☑无异常 □异常 描述"),
    ("腹　　部：□无异常 □异常 描述",
     "腹　　部：☑无异常 □异常 描述"),
]

for p in doc.paragraphs:
    apply_checkboxes_to_paragraph(p, checkbox_rules)


# ── 5. Save ───────────────────────────────────────────────
output_path = "/Users/diaoxiaodong/Desktop/JSRT LLM/ophthalmology-templates/模拟-白内障入出院记录-张明德.docx"
doc.save(output_path)
print(f"Saved to: {output_path}")
print("Done!")
