"""Error codes for failed requests. Failures are counted by code, never by name."""

NAME_EMPTY = "name_empty"
NAME_TOO_LONG = "name_too_long"
NAME_NOT_CLEAR = "name_not_clear"
GREETING_TOO_LONG = "greeting_too_long"
LIPSYNC_FAIL = "lipsync_fail"
JOIN_FAIL = "join_fail"
LOUDNESS_FAIL = "loudness_fail"
AV_DRIFT_FAIL = "av_drift_fail"
LIP_MODEL_FAIL = "lip_model_fail"
TTS_FAIL = "tts_fail"

ALL = [
    NAME_EMPTY, NAME_TOO_LONG, NAME_NOT_CLEAR, GREETING_TOO_LONG,
    LIPSYNC_FAIL, JOIN_FAIL, LOUDNESS_FAIL, AV_DRIFT_FAIL, LIP_MODEL_FAIL, TTS_FAIL,
]


class GreetingError(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail
