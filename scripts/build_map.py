"""Read the project code and build the interactive map in docs/index.html.

Standard library only. Run it again whenever the code changes:
    python scripts/build_map.py
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/wesleyosouza1/lab-exam-recommender/blob/main/"

# Map texts. Links, functions and line counts are extracted from the code.
TITLES = {
    "synthetic": (
        "Synthetic data",
        "Creates fictional laboratories, exams and 24 months of orders.",
    ),
    "segments": (
        "Segments",
        "Groups laboratories that buy similar families of exams.",
    ),
    "rules": (
        "Exam rules",
        "Finds exams that tend to appear in the same orders.",
    ),
    "volume": (
        "Expected volume",
        "Estimates orders per month from the size of each laboratory.",
    ),
    "recommend": (
        "Suggestions",
        "Picks up to five new exams for each laboratory and gives the reason.",
    ),
    "evaluate": (
        "Evaluation",
        "Hides three months, recommends without them and compares with popular exams.",
    ),
    "build_demo": (
        "Demo data",
        "Calculates in advance the suggestions that the demo shows.",
    ),
    "test_recommender": (
        "Tests",
        "Check that the future never leaks and that the README shows the real results.",
    ),
    "results": ("Results", "The numbers of the final months, saved by the evaluation."),
    "demo": ("Live demo", "Pick a laboratory and see its suggestions."),
    "sklearn": ("scikit-learn", "The library behind the K-means segments."),
}
TOUR = [
    ("synthetic", "It starts with orders", "Who ordered which exams, month by month."),
    ("segments", "Similar laboratories", "Each one is compared with those like it."),
    ("rules", "Exams that go together", "Orders with TSH often include Free T4."),
    ("recommend", "Five suggestions", "Only exams not bought in the last 12 months."),
    ("volume", "How much to expect", "A small laboratory gets a small number."),
    ("evaluate", "The test", "Did the laboratory buy the exam in the hidden months?"),
]
# Files written by a script: name of the card -> (script, files).
OUTPUTS = {
    "results": ("evaluate", ["results.json"]),
    "demo": ("build_demo", ["index.html", "demo_data.js"]),
}


def find_imports(tree, modules):
    """Project modules and external libraries used by the file."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module)
    internal = {name.split(".")[-1] for name in names} & modules
    external = {name.split(".")[0] for name in names}
    external -= modules | {"exam_recommender"} | set(sys.stdlib_module_names)
    return internal, external


def functions(tree):
    output = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            doc = (ast.get_docstring(node) or "").split("\n\n")[0]
            output.append(
                {
                    "name": node.name,
                    "args": [arg.arg for arg in node.args.args],
                    "doc": doc.replace("\n", " "),
                }
            )
    return output


def card(name, kind, **values):
    title, text = TITLES[name]
    empty = {"path": "", "lines": 0, "functions": [], "libraries": []}
    return {"id": name, "kind": kind, "title": title, "text": text, **empty, **values}


def analyze():
    package = sorted((ROOT / "exam_recommender").glob("*.py"))
    paths = [path for path in package if path.stem != "__init__"]
    paths += [ROOT / "evaluate.py", ROOT / "build_demo.py"]
    paths += sorted((ROOT / "tests").glob("test_*.py"))
    modules = {path.stem for path in paths}

    cards, uses = {}, {}
    for path in paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        uses[path.stem], libraries = find_imports(tree, modules)
        cards[path.stem] = card(
            path.stem,
            "test" if path.stem.startswith("test_") else "core",
            path=path.relative_to(ROOT).as_posix(),
            lines=len(source.splitlines()),
            functions=functions(tree),
            libraries=sorted(libraries),
        )
    for name, (script, files) in OUTPUTS.items():
        cards[name] = card(name, "output", path=files[0], files=files)
        uses[name] = {script}
    cards["sklearn"] = card("sklearn", "library")
    uses["sklearn"] = set()
    uses["segments"].add("sklearn")

    def layer(name):
        if cards[name]["kind"] == "library":
            return 0
        return 1 + max((layer(used) for used in uses[name]), default=0)

    # The library shares the first column with the files that depend on nothing.
    for name in cards:
        cards[name]["layer"] = max(layer(name) - 1, 0)
    return {
        "nodes": list(cards.values()),
        "links": [[used, name] for name in uses for used in sorted(uses[name])],
        "tour": [{"id": i, "title": title, "text": text} for i, title, text in TOUR],
        "github": GITHUB,
    }


def main():
    payload = json.dumps(analyze(), ensure_ascii=False).replace("<", "\\u003c")
    template = (ROOT / "scripts" / "map_template.html").read_text(encoding="utf-8")
    target = ROOT / "docs" / "index.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(template.replace("/*DATA*/null", payload), encoding="utf-8")
    print(f"Map written to {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
