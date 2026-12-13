
"""Rebuild the 1,056-item set from the VNHSGE GitHub repository (official exams 2019-2023, eval split).
Usage: python build_items.py OUT_FOLDER   -> OUT_FOLDER/items_clean.csv
Items that refer to an image, atlas page, chart or table, or whose four options cannot be parsed, are dropped."""
import json, re, sys, pathlib, urllib.request, urllib.parse
import pandas as pd
BASE = "https://raw.githubusercontent.com/Xdao85/VNHSGE/main/Dataset/"
SRCS = [("History", "History", "His"), ("Geography", "Geography", "Geo"), ("Biology", "Biology", "Bio"),
        ("Physics", "Physics", "Phy"), ("Chemistry", "Chemistry", "Chem"), ("Civic Education", "CivicEducation", "Civ")]

def get(path):
    u = BASE + urllib.parse.quote(path)
    return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=30).read()

def parse(subj, y, it):
    q = it.get("Question", "") or ""
    img = (it.get("Image_Question") or "").strip()
    ans = (it.get("Choice") or "").strip().upper()[:1]
    opts = re.findall(r"(?m)^\s*([ABCD])[\.\)]\s*(.+?)\s*$", q)
    flags = []
    if img: flags.append("image")
    if re.search(r"Atlat|biểu đồ|bảng số liệu|Cho bảng|Cho biểu đồ|hình vẽ|đồ thị|hình bên|sơ đồ", q, re.I): flags.append("visual_ref")
    if len({o[0] for o in opts}) != 4 or len(opts) != 4: flags.append("options_parse")
    if ans not in ("A", "B", "C", "D"): flags.append("answer")
    stem = re.sub(r"^\s*Câu\s*\d+\s*[:\.]\s*", "", re.split(r"(?m)^\s*A[\.\)]", q)[0]).strip()
    if not stem: flags.append("empty_stem")
    d = dict(opts)
    return dict(item_id=it["ID"], subject=subj, year=y, stem=stem, A=d.get("A"), B=d.get("B"), C=d.get("C"), D=d.get("D"),
                answer=ans, flags=";".join(flags))

if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "."); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for subj, folder, ab in SRCS:
        for y in range(2019, 2024):
            items = json.loads(get(f"VNHSGE-V/JSON format/eval/{folder}/MET_{ab}_IE_{y}.json").decode("utf-8-sig"))
            rows += [parse(subj, y, it) for it in items]
    df = pd.DataFrame(rows)
    clean = df[df["flags"] == ""].reset_index(drop=True)
    clean.to_csv(out / "items_clean.csv", index=False)
    print(len(df), "items read;", len(clean), "kept")
