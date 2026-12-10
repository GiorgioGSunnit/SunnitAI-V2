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

v79.19.26: the judges one call at a time -- behind SEQUENTIAL_JUDGES (default false; true turns it on) the grader's
calls (defensive_generation._graded_verdicts, graded_workers()) and the grade-3 re-ask's (_cited_threes, the same pool)
go one at a time in place of GRADED_WORKERS (6) at once, and the fit's (applicability.judge) in place of its
«concurrency» (4). Off: the pools of 79.19.25. The yes/no check (CHECK_GRADED_ENABLED off) and GRADER_VOTE keep their
pools. Default off: on three synthetic cases the grader's identical requests flipped as often one at a time as at once
(the flips are the server's), for about +65 s a case. Each fit call's own deadline (applicability.calls_each_timed) is
not this flag's: it holds either way.

79.19.40.17 (part B2): every other call before the writer too -- ai_chat._call_chat sends temperature 0 and SEED for a
call that leaves its sampling to the model (no temperature, or 0, and no seed), case_frame.request_kwargs likewise; a call
asking a temperature above 0 keeps its own. The note above holds: at temperature 0 vLLM decodes greedily, the seed pins a
call only should it sample; a difference between two runs at 0 is the server's batching, a timing (the case frame's
first reply, the first read's READ_SECONDS, a call's deadline) or a tie (part B3: broken by the article id).

  enabled()                  the flag
  sampling(temperature)      a decision call's sampling kwargs: {"temperature": 0, "seed": SEED} on; off
                             {"temperature": temperature}, {} with none
  sequential()               SEQUENTIAL_JUDGES
  workers(n)                 a judge's calls at once: 1 under SEQUENTIAL_JUDGES, else n
"""

from typing import Any, Dict, Optional

from . import feature_flags

FLAG = "DETERMINISTIC_CALLS"
SEED = 7919
SEQUENTIAL_FLAG = "SEQUENTIAL_JUDGES"


def enabled() -> bool:
    return feature_flags.enabled(FLAG, default=True)


def sampling(temperature: Optional[float] = None) -> Dict[str, Any]:
    """The decision call's sampling kwargs: on, temperature 0 and SEED; off, the temperature it passes (none: {})."""
    if enabled():
        return {"temperature": 0, "seed": SEED}
    return {} if temperature is None else {"temperature": temperature}


def sequential() -> bool:
    return feature_flags.enabled(SEQUENTIAL_FLAG)


def workers(n: int) -> int:
    """A judge's calls at once: 1 under SEQUENTIAL_JUDGES, else n."""
    return 1 if sequential() else n
