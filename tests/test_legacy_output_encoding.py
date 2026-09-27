"""Публичный режим v1: внешние заголовки/ссылки не становятся HTML/JavaScript."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest


HTML = Path(__file__).resolve().parents[1] / "static" / "index.html"


def test_legacy_script_encodes_untrusted_document_values():
    node = shutil.which("node")
    if not node:
        pytest.skip("проверка JavaScript требует Node.js (есть в веб-сборке CI)")
    script = re.search(r"<script>(.*?)</script>", HTML.read_text(), re.S).group(1)
    setup = """
const vm=require('node:vm');
const element=()=>({hidden:true,innerHTML:'',addEventListener:()=>{},style:{}});
const elements={};
const context={URL, document:{querySelector:s=>elements[s]??=(element())},
  fetch:()=>Promise.resolve({json:()=>Promise.resolve({items:[]})})};
vm.createContext(context);
"""
    payload = "<img src=x onerror=alert(1)> & ' \""
    probe = """
const t={rank:1,term:payload,score:.9,escore:payload,first_year:payload,
 growth_x:payload,total_works:1,series:{2025:1,2026:2},motivation:payload,
 top_institutions:{[payload]:1},top_countries:{[payload]:1},
 examples:[{id:'javascript:alert(1)',title:payload,source:payload}]};
const result=vm.runInContext('card(t,[2025,2026])',context);
console.log(JSON.stringify({result,
 unsafe:vm.runInContext("safeLink('javascript:alert(1)')",context),
 data:vm.runInContext("safeLink('data:text/html,<script>bad</script>')",context),
 safe:vm.runInContext("safeLink('https://example.org/a?x=1&y=2')",context)}));
"""
    code = setup + "vm.runInContext(" + json.dumps(script) + ",context);\n"
    code += "context.payload=" + json.dumps(payload) + ";\n"
    code += "vm.runInContext(" + json.dumps(probe.split("const result=")[0]) + ",context);\n"
    code += "const payload=context.payload;\n" + "const result=" + probe.split("const result=")[1]
    result = subprocess.run([node, "-e", code], check=True, text=True,
                            capture_output=True, timeout=10)
    data = json.loads(result.stdout)
    assert "<img" not in data["result"]
    assert "&lt;img" in data["result"]
    assert 'href="#"' in data["result"]
    assert data["unsafe"] == data["data"] == "#"
    assert data["safe"] == "https://example.org/a?x=1&amp;y=2"
    assert 'style="' not in data["result"]
