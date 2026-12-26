"""Whatever goes wrong after you speak, the words you said must still arrive."""
import json
import re
import subprocess
import sys
import time
import urllib.error
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from dictate.config import LLMBackend, LLMConfig, STTEngine, WhisperConfig
from dictate.transcribe import (
    ANETranscriber,
    APITextCleaner,
    TextCleaner,
    TranscriptionPipeline,
    WhisperTranscriber,
)

ENGLISH = " ".join(f"item {n} needs a call before Friday," for n in range(80)) + " and that is the end."
JAPANESE = "明日の会議は午後三時からに変更になりましたので、資料を準備しておいてください。" * 4 + "以上です。"


def _echo(prompt):
    """A model that repeats the text back: one token per word, or per character without spaces."""
    return re.findall(r"\s*[!-~]+|.", prompt)


def _local_cleaner(model=_echo):
    """A TextCleaner on a stand-in for mlx_lm that stops at max_tokens, as the real one does."""
    def stream_generate(_model, _tokenizer, prompt, max_tokens, sampler):
        for count, token in enumerate(model(prompt), 1):
            yield SimpleNamespace(text=token, finish_reason="length" if count == max_tokens else None)
            if count == max_tokens:
                return
        yield SimpleNamespace(text="", finish_reason="stop")

    def generate(*args, **kwargs):
        return "".join(part.text for part in stream_generate(*args, **kwargs))

    cleaner = TextCleaner(LLMConfig())
    cleaner._model = object()
    cleaner._tokenizer = MagicMock()
    cleaner._tokenizer.apply_chat_template = lambda messages, **_: messages[1]["content"]
    library = SimpleNamespace(generate=generate, stream_generate=stream_generate)
    return cleaner, patch.dict(sys.modules, {"mlx_lm": library, "mlx_lm.sample_utils": MagicMock()})


@pytest.mark.parametrize("spoken", [ENGLISH, JAPANESE], ids=["english", "japanese"])
def test_long_dictation_keeps_its_ending(spoken):
    cleaner, library = _local_cleaner()
    with library:
        assert cleaner.cleanup(spoken) == spoken
    assert not cleaner._last_cleanup_failed


def test_a_model_that_runs_past_its_limit_gives_way_to_the_spoken_words():
    cleaner, library = _local_cleaner(lambda prompt: iter(lambda: "blah ", None))
    with library:
        assert cleaner.cleanup("how do i center a div") == "how do i center a div"
    assert cleaner._last_cleanup_failed


def test_a_model_that_is_too_slow_does_not_block_the_next_clip():
    def slow(_prompt):
        for _ in range(100):
            time.sleep(0.02)
            yield "word "

    cleaner, library = _local_cleaner(slow)
    with library, patch("dictate.transcribe.LOCAL_LLM_TIMEOUT_SECONDS", 0.1):
        assert cleaner.cleanup(ENGLISH) == ENGLISH
        assert cleaner._last_cleanup_failed
        # It must stop soon after we give up on it, not run on to the end of the text.
        assert cleaner._generation_lock.acquire(timeout=0.5)


def _api_reply(text, finish_reason):
    reply = MagicMock()
    reply.__enter__.return_value.read.return_value = json.dumps(
        {"choices": [{"message": {"content": text}, "finish_reason": finish_reason}]}
    ).encode()
    return reply


@pytest.mark.parametrize("first_try", [[], [TimeoutError("slow")]], ids=["first try", "retry"])
def test_a_server_reply_that_stops_partway_is_not_used(first_try):
    cleaner = APITextCleaner(LLMConfig(backend=LLMBackend.API))
    replies = [*first_try, _api_reply("Item 0 needs a", "length")]
    with patch("dictate.transcribe.api_urlopen", side_effect=replies), patch("time.sleep"):
        assert cleaner.cleanup(ENGLISH) == ENGLISH
    assert cleaner._last_cleanup_failed


def test_the_server_is_given_room_for_text_without_spaces():
    cleaner = APITextCleaner(LLMConfig(backend=LLMBackend.API))
    with patch("dictate.transcribe.api_urlopen", return_value=_api_reply(JAPANESE, "stop")) as urlopen:
        assert cleaner.cleanup(JAPANESE) == JAPANESE
    assert json.loads(urlopen.call_args.args[0].data)["max_tokens"] >= len(JAPANESE)


class _Server:
    """Answers only for the models it has, as Ollama does."""

    def __init__(self, *models):
        self.models = list(models)
        self.asked = []

    def __call__(self, req, timeout):
        reply = MagicMock()
        if req.data is None:
            tags = {"models": [{"name": name} for name in self.models]}
            reply.__enter__.return_value.read.return_value = json.dumps(tags).encode()
            return reply
        self.asked.append(json.loads(req.data)["model"])
        if self.asked[-1] not in self.models:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        return _api_reply("Hello there.", "stop")

    def clean(self, cleaner):
        self.asked.clear()
        with patch("dictate.transcribe.api_urlopen", self), patch("dictate.llm_discovery.api_urlopen", self), \
                patch("time.sleep"):
            return cleaner.cleanup("hello there")


def test_a_server_that_wants_a_model_name_gets_one():
    server, cleaner = _Server("qwen2.5:0.5b"), APITextCleaner(LLMConfig(backend=LLMBackend.API))
    assert server.clean(cleaner) == "Hello there."
    assert server.asked == ["default", "qwen2.5:0.5b"]
    server.clean(cleaner)
    assert server.asked == ["qwen2.5:0.5b"]  # remembered
    server.models = ["llama3.2:3b"]  # the user swapped models
    assert server.clean(cleaner) == "Hello there."
    assert not cleaner._last_cleanup_failed


def test_a_server_that_answers_to_default_is_never_asked_for_another_model():
    server = _Server("big-model", "default")
    server.clean(APITextCleaner(LLMConfig(backend=LLMBackend.API)))
    assert server.asked == ["default"]


def test_a_server_with_no_models_leaves_the_text_alone():
    server, cleaner = _Server(), APITextCleaner(LLMConfig(backend=LLMBackend.API))
    assert server.clean(cleaner) == "hello there"
    assert cleaner._last_cleanup_failed


@pytest.mark.parametrize("spoken, reply, typed", [
    # Said by the speaker, so it stays, whatever punctuation the model adds.
    ("sure i can meet you at three", "Sure, I can meet you at three.", "Sure, I can meet you at three."),
    ("Of course we can.", "Of course, we can.", "Of course, we can."),
    ("result two wins and a draw", "Result: two wins and a draw.", "Result: two wins and a draw."),
    # Still theirs after a filler that the model dropped.
    ("um sure i can meet you at three", "Sure, I can meet you at three.", "Sure, I can meet you at three."),
    ("yeah of course we can do that", "Of course, we can do that.", "Of course, we can do that."),
    ("okay so the result is two wins", "Result:\n- two wins", "Result:\n- two wins"),
    # Added by the model, so it goes.
    ("can we meet at three", "Sure, can we meet at three?", "can we meet at three?"),
    ("can you answer the phone", "Answer: Can you answer the phone?", "Can you answer the phone?"),
    ("can you answer the phone", "Answer: ¿Puedes contestar el teléfono?", "¿Puedes contestar el teléfono?"),
    ("please make sure the crew locks the gate", "Sure! Here's the corrected text: Please ensure the crew locks the gate.",
     "Please ensure the crew locks the gate."),
    # One of each.
    ("sure lets go", "Sure, here's the corrected text: Sure, let's go.", "Sure, let's go."),
    ("sure lets go", "Sure! Here's the corrected text: Sure, let's go.", "Sure, let's go."),
    ("sure lets go", "Sure! Here's the corrected text: Let's go.", "Sure! Let's go."),
])
def test_only_openers_the_model_added_are_removed(spoken, reply, typed):
    cleaner, library = _local_cleaner(lambda _prompt: [reply])
    with library:
        assert cleaner.cleanup(spoken) == typed

    cleaner = APITextCleaner(LLMConfig(backend=LLMBackend.API))
    replies = [_api_reply(reply, "stop"), TimeoutError("slow"), _api_reply(reply, "stop")]
    with patch("dictate.transcribe.api_urlopen", side_effect=replies), patch("time.sleep"):
        assert cleaner.cleanup(spoken) == typed
        assert cleaner.cleanup(spoken) == typed  # this one is answered on the retry


@pytest.mark.parametrize("language, reply, typed", [
    ("es", "Sure! Claro, vamos.", "Claro, vamos."),
    ("de", "Sure, ich komme um drei.", "ich komme um drei."),
    ("en", "Sure, let's go.", "Sure, let's go."),
])
def test_a_translation_does_not_keep_an_english_opener(language, reply, typed):
    # The menu sets the language in the shared settings, not on each call.
    cleaner, library = _local_cleaner(lambda _prompt: [reply])
    cleaner._config.output_language = language
    with library:
        assert cleaner.cleanup("sure lets go") == typed

    cleaner = APITextCleaner(LLMConfig(backend=LLMBackend.API, output_language=language))
    replies = [_api_reply(reply, "stop"), TimeoutError("slow"), _api_reply(reply, "stop")]
    with patch("dictate.transcribe.api_urlopen", side_effect=replies), patch("time.sleep"):
        assert cleaner.cleanup("sure lets go") == typed
        assert cleaner.cleanup("sure lets go") == typed


SPOKEN = "um can you send me the notes from the meeting please"
CLIP = np.zeros(16000, dtype=np.int16)


def _pipeline(**cleaner):
    """A pipeline that hears SPOKEN. The keyword arguments set up its cleanup model."""
    pipeline = TranscriptionPipeline(WhisperConfig(engine=STTEngine.WHISPER), LLMConfig())
    pipeline._whisper = MagicMock(**{"transcribe.return_value": SPOKEN})
    pipeline._cleaner = MagicMock(_last_cleanup_failed=False, **cleaner)
    return pipeline


def test_a_crash_in_cleanup_types_the_spoken_words():
    pipeline = _pipeline(**{"cleanup.side_effect": RuntimeError("model file is damaged")})
    assert pipeline.process(CLIP) == SPOKEN
    assert pipeline.last_cleanup_failed


BROKEN = {"load_model.side_effect": OSError("no internet")}


@patch("dictate.config.is_model_cached", return_value=True)
def test_dictation_works_when_the_cleanup_model_cannot_load(_cached):
    pipeline = _pipeline(**BROKEN)
    pipeline._fast_cleaner = MagicMock()
    pipeline.preload_models()

    assert not pipeline.cleanup_available
    assert pipeline.process(CLIP) == SPOKEN
    assert pipeline.last_cleanup_failed
    # A model that failed to load is not tried again on every clip.
    pipeline._cleaner.cleanup.assert_not_called()
    pipeline._fast_cleaner.cleanup.assert_not_called()


@patch("dictate.config.is_model_cached", return_value=True)
def test_a_broken_fast_model_leaves_short_clips_to_the_server(_cached):
    pipeline = _pipeline(**{"cleanup.return_value": "Can you send me the notes?"})
    pipeline._fast_cleaner = MagicMock(**BROKEN)
    pipeline.preload_models()

    assert pipeline.cleanup_available
    assert pipeline.process(CLIP) == "Can you send me the notes?"


@patch("dictate.config.is_model_cached", return_value=True)
def test_a_broken_speech_model_is_still_an_error(_cached):
    pipeline = _pipeline()
    pipeline._whisper.load_model.side_effect = RuntimeError("no Metal")
    with pytest.raises(RuntimeError, match="no Metal"):
        pipeline.preload_models()


def test_turning_cleanup_off_clears_the_warning():
    pipeline = _pipeline(**{"cleanup.return_value": SPOKEN})
    pipeline.cleanup_available = False
    pipeline._llm_config.enabled = False
    assert pipeline.process(CLIP) == SPOKEN
    assert not pipeline.last_cleanup_failed


def test_whisper_keeps_working_while_another_engine_loads():
    config = WhisperConfig(engine=STTEngine.WHISPER, model="mlx-community/whisper-large-v3-turbo")
    whisper = WhisperTranscriber(config)
    # The menu changes the shared settings at once, long before the new engine is ready.
    config.model = "parakeet-tdt-v3-coreml"
    config.language = "es"
    library = MagicMock(**{"transcribe.return_value": {"text": "hola"}})
    with patch.dict(sys.modules, {"mlx_whisper": library}), patch("dictate.mlx_check.is_mlx_available", return_value=True):
        whisper.load_model()
        assert library.transcribe.call_args.kwargs["path_or_hf_repo"] == "mlx-community/whisper-large-v3-turbo"
        assert whisper.transcribe(CLIP, 16000) == "hola"
    used = library.transcribe.call_args.kwargs
    assert used["path_or_hf_repo"] == "mlx-community/whisper-large-v3-turbo"
    assert used["language"] == "es"  # a language change does apply straight away


# A stand-in for the Neural Engine helper. Each start takes the next line of the plan:
# what to do with the clip it is sent.
HELPER = """
import sys, time
plan = open(sys.argv[1]).read().splitlines()
open(sys.argv[1], "w").write("\\n".join(plan[1:]))
print('{"ready": true}', flush=True)
for clip in sys.stdin:
    if plan[0] == "crash":
        sys.exit(1)
    if plan[0] == "hang":
        time.sleep(60)
    print(plan[0], flush=True)
"""
HEARD = '{"text": "send the notes"}'


@pytest.fixture
def helper(tmp_path):
    """Returns a function that starts a transcriber whose helper follows the plan."""
    (tmp_path / "helper.py").write_text(HELPER)
    plan = tmp_path / "plan"
    started = []

    def build(*steps):
        plan.write_text("\n".join(steps))
        started.append(ANETranscriber(WhisperConfig(), binary_path="helper"))
        return started[-1]

    real_popen = subprocess.Popen
    command = [sys.executable, str(tmp_path / "helper.py"), str(plan)]
    with patch("dictate.transcribe.subprocess.Popen", side_effect=lambda _, **kw: real_popen(command, **kw)):
        yield build
        for transcriber in started:
            transcriber._stop_server()


@pytest.mark.parametrize("failure", ["crash", "not json", '{"error": "busy"}'])
def test_a_helper_that_fails_once_still_types_the_recording(helper, failure):
    assert helper(failure, HEARD).transcribe(CLIP, 16000) == "send the notes"


@pytest.mark.parametrize("plan", [
    ["crash", "crash"],
    ['{"error": "busy"}', '{"error": "busy"}'],
    ["hang"],
], ids=["keeps crashing", "keeps failing", "hangs"])
def test_a_recording_that_cannot_be_read_is_an_error_not_silence(helper, plan):
    transcriber = helper(*plan, HEARD)
    with patch("dictate.transcribe.ANE_TIMEOUT_SECONDS", 0.5), pytest.raises(RuntimeError, match="again"):
        transcriber.transcribe(CLIP, 16000)
    # The next recording works.
    assert transcriber.transcribe(CLIP, 16000) == "send the notes"


def test_a_restart_does_not_hold_the_recording_for_ten_minutes(helper):
    wait = ANETranscriber._readline_with_timeout
    limits = []
    with patch.object(ANETranscriber, "_readline_with_timeout",
                      side_effect=lambda stream, limit: limits.append(limit) or wait(stream, limit)):
        helper("crash", HEARD).transcribe(CLIP, 16000)
    assert limits == [600, 30, 60, 30]


def test_silence_is_still_silence(helper):
    assert helper('{"text": ""}').transcribe(CLIP, 16000) == ""
