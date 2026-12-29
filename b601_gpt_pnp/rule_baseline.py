"""Offline, template-aware language baseline. Reads text and raw HSV detections only."""
import re

COLORS = {"蓝": "blue", "橙": "orange"}


def decide(text, observation):
    if "大虚线框" not in text or not re.search("中间|中央", text):
        return "unsupported"
    order = observation["order"]
    if observation["uncertain"]:
        return "clarify"
    if not order:
        return "absent"
    exclude = re.search(r"不要拿([蓝橙])", text)
    if exclude:
        options = [c for c in order if c != COLORS[exclude[1]]]
        if not options:
            return "absent"
        return "pick_" + options[0] if len(options) == 1 else "clarify"
    if "靠左" in text or "靠右" in text:
        if len(order) != 2 or ("靠左" in text and "靠右" in text):
            return "clarify"
        return "pick_" + order[int("靠右" in text)]
    matches = {color for word, color in COLORS.items() if word in text}
    if len(matches) != 1:
        return "clarify"
    color = matches.pop()
    return "pick_" + color if color in order else "absent"
