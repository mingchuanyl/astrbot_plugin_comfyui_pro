"""人物 LoRA 标签审核兜底回归测试。

运行：
    cd /AstrBot/data/plugins/astrbot_plugin_comfyui_pro
    python tests/test_lora_hint_alignment_fallback.py

覆盖：
1. provider 直接报错（模拟 402）
2. provider 超时（SlowProvider）
3. provider 返回空内容（耗时后才空）
三条路径都必须注入“规则预筛后的候选集”，保留触发词，且不能混入规则删除项。
"""
import asyncio
import copy
import json
import sys
import time
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, "/AstrBot")
sys.path.insert(0, str(PLUGIN_DIR))

from comfyui_api import ComfyUI  # noqa: E402

CONFIG_PATH = Path("/AstrBot/data/config/astrbot_plugin_comfyui_pro_config.json")
DATA_DIR = Path("/AstrBot/data/plugin_data/astrbot_plugin_comfyui_pro")

PROMPT = (
    "1girl, @magakii, lanyinbutterfly, short black hair, red eyes, "
    "white dress, bare legs, sneakers, from behind, looking at viewer"
)
REQUEST_TEXT = "画一个黑色短发红眼、穿白裙和运动鞋、背对镜头的女孩子，用 magakii 和 lanyin"
EXPECTED_CONFLICTS = {
    "purple hair",
    "long hair",
    "multicolored hair",
    "black dress",
    "pantyhose",
    "black footwear",
    "high heels",
    "ponytail",
    "side ponytail",
    "blue footwear",
    "tachi-e",
    "orange eyes",
    "black pantyhose",
    "gradient hair",
    "yellow eyes",
    "high ponytail",
    "profile",
    "from side",
    "straight-on",
    "twintails",
}


class ErrorProvider:
    """模拟上游 402 之类的直接报错。"""

    async def text_chat(self, **kwargs):
        raise RuntimeError("HTTP 402 Payment Required")


class SlowProvider:
    """模拟 deepseek-v4.1-flash 这类慢模型，故意超过审核超时。"""

    def __init__(self, delay):
        self.delay = delay

    async def text_chat(self, **kwargs):
        await asyncio.sleep(self.delay)
        return type(
            "Response",
            (),
            {"completion_text": '{"loras":{"lora_1":{"keep":[]}}}'},
        )()


class EmptyReasoningProvider:
    """模拟思考很久后 completion_text 为空、只有 reasoning_content 的情况。"""

    def __init__(self, delay=0.3):
        self.delay = delay

    async def text_chat(self, **kwargs):
        await asyncio.sleep(self.delay)
        return type(
            "Response",
            (),
            {
                "completion_text": "",
                "reasoning_content": "I need to compare many tags... " * 20,
            },
        )()


def build_api():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    return ComfyUI(config, DATA_DIR)


def build_selections(api):
    entries = api._parse_manual_lora_lines()
    by_name = {entry["display_name"]: entry for entry in entries}
    magakii = by_name["magakii"]
    lanyin = by_name["lanyin_3142162"]

    # 模拟 resolve_lora_selections 的输出：lanyin 当前会把全量 59 条直塞。
    lanyin_all = api.get_lora_candidate_tags(lanyin)
    lanyin_selection = copy.deepcopy(lanyin)
    lanyin_selection.update(
        {
            "selected_prompt_hints": lanyin_all,
            "prompt_hints": lanyin_all,
            "strength": 0.8,
        }
    )
    magakii_selection = copy.deepcopy(magakii)
    magakii_selection.update(
        {
            "selected_prompt_hints": ["@magakii"],
            "prompt_hints": ["@magakii"],
            "strength": 0.7,
        }
    )
    return [magakii_selection, lanyin_selection]


async def run_case(name, provider, expect_status, timeout_override=None):
    api = build_api()
    if timeout_override is not None:
        api.align_person_lora_hints_timeout = timeout_override
    selections = build_selections(api)
    original_lanyin_count = len(selections[1]["selected_prompt_hints"])

    started = time.monotonic()
    aligned, summary = await api.align_person_lora_hints(
        PROMPT, selections, request_text=REQUEST_TEXT, provider=provider
    )
    elapsed = time.monotonic() - started

    assert summary["status"] == expect_status, (name, summary)
    assert summary["groups"], (name, summary)
    group = summary["groups"][0]
    assert group["name"].startswith("lanyin"), (name, group)
    assert "lanyinbutterfly" in group["protected"], (name, group)

    kept = group["kept"]
    dropped = set(group["dropped"])
    assert dropped >= EXPECTED_CONFLICTS, (name, EXPECTED_CONFLICTS - dropped)
    assert set(kept).isdisjoint(dropped), (name, set(kept) & dropped)

    selected = aligned[1]["selected_prompt_hints"]
    assert selected[0] == "lanyinbutterfly", (name, selected[:3])
    assert set(selected).isdisjoint(dropped), (name, set(selected) & dropped)
    assert len(selected) == 1 + len(kept), (name, len(selected), len(kept))
    assert len(selected) < original_lanyin_count, (name, len(selected), original_lanyin_count)

    final_prompt, injected = api._inject_selected_lora_prompt_hints(PROMPT, aligned)
    # 触发词已在草稿 prompt 中时会去重；这种情况下只要最终 prompt 保留即可。
    assert "lanyinbutterfly" in final_prompt, (name, final_prompt)
    assert "@magakii" in final_prompt, (name, final_prompt)
    assert set(injected).isdisjoint(dropped), (name, set(injected) & dropped)

    print(f"\n=== {name} ===")
    print(f"status={summary['status']} elapsed={elapsed:.2f}s reason={summary.get('reason', '')}")
    print(f"lanyin 原始直塞 {original_lanyin_count} -> 兜底注入 {len(selected)}（触发词 1 + 预筛保留 {len(kept)}）")
    print(f"规则删除 {len(dropped)} 条：{', '.join(sorted(dropped))}")
    print(f"实际注入：{', '.join(injected)}")
    return elapsed


async def main():
    actual_timeout = build_api().align_person_lora_hints_timeout
    print(f"默认审核超时 = {actual_timeout:.1f}s")

    error_elapsed = await run_case("provider 报错（402）", ErrorProvider(), "provider_error")
    timeout_elapsed = await run_case(
        "provider 超时（SlowProvider）",
        SlowProvider(actual_timeout + 5),
        "timeout",
    )
    empty_elapsed = await run_case(
        "provider 空内容（耗时有 reasoning）",
        EmptyReasoningProvider(),
        "empty_response",
        timeout_override=min(actual_timeout, 2.0),
    )

    print("\n=== 实测耗时 ===")
    print(f"报错路径: {error_elapsed:.3f}s")
    print(f"超时路径: {timeout_elapsed:.3f}s（配置阈值 {actual_timeout:.1f}s）")
    print(f"空内容路径: {empty_elapsed:.3f}s")
    print("\nALL FALLBACK TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
