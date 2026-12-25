"""Whatever goes wrong after you speak, the words you said must still arrive."""
import json
import re
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from dictate.config import LLMBackend, LLMConfig
from dictate.transcribe import APITextCleaner, TextCleaner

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


@pytest.mark.parametrize("spoken, reply, typed", [
    # Said by the speaker, so it stays, whatever punctuation the model adds.
    ("sure i can meet you at three", "Sure, I can meet you at three.", "Sure, I can meet you at three."),
    ("Of course we can.", "Of course, we can.", "Of course, we can."),
    ("result two wins and a draw", "Result: two wins and a draw.", "Result: two wins and a draw."),
    # Added by the model, so it goes.
    ("can we meet at three", "Sure, can we meet at three?", "can we meet at three?"),
    # One of each.
    ("sure lets go", "Sure, here's the corrected text: Sure, let's go.", "Sure, let's go."),
])
def test_only_openers_the_model_added_are_removed(spoken, reply, typed):
    cleaner, library = _local_cleaner(lambda _prompt: [reply])
    with library:
        assert cleaner.cleanup(spoken) == typed

    cleaner = APITextCleaner(LLMConfig(backend=LLMBackend.API))
    with patch("dictate.transcribe.api_urlopen", return_value=_api_reply(reply, "stop")):
        assert cleaner.cleanup(spoken) == typed
