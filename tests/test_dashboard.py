"""Runs the script of src/dashboard/index.html in node, with a stand-in for the browser page."""

import json
import re
import shutil
import subprocess
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

PAGE = """
const elements = {};
const element = () => ({
  style: {}, children: [], html: '', textContent: '',
  get innerHTML() { return this.html; },
  set innerHTML(html) { this.html = html; this.children = []; },
  addEventListener(type, handler) { this.handler = handler; },
  appendChild(child) { this.children.push(child); },
});
const document = {
  getElementById: (id) => (elements[id] ??= element()),
  createElement: element,
};
class FileReader { readAsText(file) { this.onload({ target: { result: file.text } }); } }
"""

QUICK_BENCH: dict[str, dict[str, Any]] = {
    "single_1.json": {
        "mmlu": {"accuracy": 0.6},
        "gsm8k": {"accuracy": 0.25},
        "arc_challenge": {"accuracy": 0.95},
    },
    "orchestrated_1.json": {
        "mmlu": {"accuracy": 0.7},
        "gsm8k": {"accuracy": 0.7},
        "arc_challenge": {"accuracy": 1.0},
    },
}
RUN_BENCHMARKS: dict[str, dict[str, Any]] = {
    "single_1.json": {
        "mmlu": {"mmlu": {"acc,none": 0.5, "acc_stderr,none": 0.1}},
        "math": {"minerva_math": {"exact_match,none": 0.4}},
        "humaneval": {"error": "timed out"},
    },
    "orchestrated_1.json": {
        "mmlu": {"mmlu": {"acc,none": 0.4, "acc_stderr,none": 0.1}},
        "math": {"minerva_math": {"exact_match,none": 0.3}},
    },
}


def show(pytestconfig: pytest.Config, files: dict[str, dict[str, Any]]) -> list[str]:
    """Load result files into the page. Returns the text of the summary and of each card."""
    html = (pytestconfig.rootpath / "src/dashboard/index.html").read_text()
    page_script = html.split("<script>")[1].split("</script>")[0]
    upload = [
        {"name": name, "text": json.dumps({"config": "x", "benchmarks": benchmarks})}
        for name, benchmarks in files.items()
    ]
    script = f"""{PAGE}{page_script}
    elements['file-input'].handler({{ target: {{ files: {json.dumps(upload)} }} }});
    const summary = elements['narrative'].innerHTML || elements['narrative'].textContent;
    const cards = elements['charts-grid'].children.map((card) => card.innerHTML);
    console.log(JSON.stringify([summary, ...cards]));
    """
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return [re.sub(r"<[^>]+>", " ", text) for text in json.loads(out.stdout)]


def test_shows_the_accuracy_of_quick_bench_results(pytestconfig: pytest.Config) -> None:
    summary, *cards = show(pytestconfig, QUICK_BENCH)

    assert [re.findall(r"[\w.%]+", card) for card in cards] == [
        ["MMLU", "Single", "Model", "60.0%", "Orchestrated", "70.0%"],
        ["GSM8K", "Single", "Model", "25.0%", "Orchestrated", "70.0%"],
        ["ARC_CHALLENGE", "Single", "Model", "95.0%", "Orchestrated", "100.0%"],
    ]
    assert re.findall(r"[+-]?[\d.]+(?=%| point)", summary) == ["80.0", "60.0", "+20.0"]


def test_shows_the_accuracy_of_lm_eval_results(pytestconfig: pytest.Config) -> None:
    summary, *cards = show(pytestconfig, RUN_BENCHMARKS)

    assert [re.findall(r"[\d.]+%", card) for card in cards] == [
        ["50.0%", "40.0%"],
        ["40.0%", "30.0%"],
    ]
    assert re.findall(r"[+-]?[\d.]+(?=%| point)", summary) == ["35.0", "45.0", "-10.0"]


def test_asks_for_more_files_when_nothing_can_be_compared(pytestconfig: pytest.Config) -> None:
    files = {
        "single_1.json": {"mmlu": {"accuracy": 0.6}},
        "orchestrated_1.json": {"gsm8k": {"accuracy": 0.7}},
    }
    assert "Upload more" in show(pytestconfig, files)[0]
