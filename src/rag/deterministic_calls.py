"""v79.19.24: the five decision calls sent deterministic -- the grader (defensive_generation._graded_batch), the grade-3
re-ask (defensive_generation._cited_threes), the fit (applicability.request_kwargs), the analysis step
(analysis_step.request_kwargs, the fit's body) and the opinion writer (opinion_writer._default_call).

Behind DETERMINISTIC_CALLS (default true; false turns it off): each of the five at temperature 0 with a fixed per-request
seed (SEED, the OpenAI/vLLM «seed»); thinking as each call has it (the writer's on under LLM_THINKING=per_call, the
others off). Off: each call as before -- the temperature it passes (the writer: none, chat_model's own 0), no seed.
GRADER_VOTE's votes are the grader's calls: on, GRADER_VOTE_TEMPERATURE is not read.

Before 79.19.24 all five were already at temperature 0 and none sent top_p or a seed. vLLM decodes a temperature-0
request greedily and reads the seed only when it samples (temperature above 0): the seed pins the five calls should one
ever run above 0; a difference between two runs at 0 is the server's (its batching), not the request's.

  enabled()                  the flag
  sampling(temperature)      a decision call's sampling kwargs: {"temperature": 0, "seed": SEED} on; off
                             {"temperature": temperature}, {} with none
"""

from typing import Any, Dict, Optional

from . import feature_flags

FLAG = "DETERMINISTIC_CALLS"
SEED = 7919


def enabled() -> bool:
    return feature_flags.enabled(FLAG, default=True)


def sampling(temperature: Optional[float] = None) -> Dict[str, Any]:
    """The decision call's sampling kwargs: on, temperature 0 and SEED; off, the temperature it passes (none: {})."""
    if enabled():
        return {"temperature": 0, "seed": SEED}
    return {} if temperature is None else {"temperature": temperature}
