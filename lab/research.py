"""Observation and optional local rule proposals. No model controls the simulator."""
import json
import random
import urllib.request
import zlib

import numpy as np

from .engine import World


def propose(model=None, rng=None):
    rng = rng or random.SystemRandom()
    if model and not model.endswith((":cloud", "-cloud")):
        payload = dict(model=model, stream=False, format="json", options={"num_predict": 64},
                       prompt='Suggest one outer-totalistic rule to test for recurrence. '
                       'Reply only with {"rule":"B36/S23"} or another rule. '
                       'Birth counts 1-8, survival 0-8, sorted unique.')
        req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=6) as response:
                proposal = json.loads(json.load(response)["response"])
            if isinstance(proposal, dict) and set(proposal) == {"rule"}:
                rule = proposal["rule"]
                World(rule, 1)
                if isinstance(rule, str) and rule.startswith("B") and rule[1].isdigit():
                    return rule, "local:" + model
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            pass
    b, s = rng.randrange(1, 256), rng.randrange(512)
    digits = lambda mask, offset: "".join(str(i + offset) for i in range(9) if mask >> i & 1)
    return "B" + digits(b, 1) + "/S" + digits(s, 0), "random-fallback" if model else "random"


def observe(frames):
    """Exact full-state recurrence. For real-valued fields, equality is bitwise."""
    seen = {}
    start = period = None
    for t, a in enumerate(frames):
        key = a.tobytes()
        if key in seen:
            start = seen[key]
            period = t - start
            break
        seen[key] = t
    a = frames[-1]
    activity = float(np.mean(a != frames[-2]))
    stats = {"period": period, "start": start, "activity": activity,
             "mean": float(a.mean()), "compressed": len(zlib.compress(a.tobytes()))}
    if a.ndim == 2:
        y, x = a.shape
        stats["block_sd"] = [float(a.reshape(y//n, n, x//n, n).mean((1, 3)).std())
                             for n in (2, 4, 8) if x % n == 0 and y % n == 0]
    return stats


def research_card(stats):
    if stats["period"]:
        p, t = stats["period"], stats["start"]
        return (f"第 {t} 與 {t+p} 步的完整狀態相同，週期為 {p}。固定規則下，"
                "相同狀態會產生相同的下一步。換一個獨立種子，還會出現相同週期嗎？")
    return ("這段軌跡中未見整體狀態精確重複。更長的循環或數值漂移仍有可能。"
            "可延長觀測並用獨立引擎比對。這項結果不足以判定生命或意識。")
