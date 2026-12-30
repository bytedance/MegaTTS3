from types import SimpleNamespace

import torch

from tts.frontend_function import g2p

SPEECH_START = 1000
EOS = 800 + 1 + SPEECH_START  # 1801
PROMPT = [1, 2, 3]  # tokenizer output for '<BOT>...<BOS>'
SPEECH_TOKEN = 145 + SPEECH_START  # appended by g2p() before generate()


class FakeTokenizer:
    def __init__(self, pad_token_id=0):
        self.pad_token_id = pad_token_id

    def __call__(self, text):
        return {"input_ids": list(PROMPT)}


class FakeModel:
    def __init__(self, generated_tokens):
        self.config = SimpleNamespace(eos_token_id=999)
        self._generated = generated_tokens
        self.last_kwargs = {}

    def generate(self, input_ids, **kwargs):
        self.last_kwargs = kwargs
        prompt = input_ids[0].tolist()
        return torch.LongTensor([prompt + self._generated])


def _fake_self(generated_tokens, pad_token_id=0):
    return SimpleNamespace(
        g2p_tokenizer=FakeTokenizer(pad_token_id=pad_token_id),
        g2p_model=FakeModel(generated_tokens),
        speech_start_idx=SPEECH_START,
        device="cpu",
        precision=torch.float32,
    )


def test_g2p_drops_trailing_eos():
    # generated tokens only (the fake model prepends the prompt, whose last
    # token is the speech token 145+SPEECH_START -> leading sil phone 145)
    fake = _fake_self([1010, 1020, EOS])
    ph_pred, tone_pred = g2p(fake, "hello")
    assert ph_pred.tolist() == [[145, 10, 20]]
    assert tone_pred.tolist() == [[3, 3, 3]]


def test_g2p_keeps_last_token_when_truncated_without_eos():
    # Regression for issue #83: when generation hits max_new_tokens the
    # final token is a real phone; the old `outputs[:, len:-1]` slice
    # silently dropped it.
    fake = _fake_self([1010, 1020])
    ph_pred, _ = g2p(fake, "hello")
    assert ph_pred.tolist() == [[145, 10, 20]]


def test_g2p_passes_attention_mask_and_pad_token():
    fake = _fake_self([1010, EOS])
    g2p(fake, "hello")
    kwargs = fake.g2p_model.last_kwargs
    assert kwargs["attention_mask"].tolist() == [[1, 1, 1, 1]]
    assert kwargs["pad_token_id"] == 0
    assert kwargs["eos_token_id"] == EOS


def test_g2p_pad_token_falls_back_to_model_eos():
    fake = _fake_self([1010, EOS], pad_token_id=None)
    g2p(fake, "hello")
    assert fake.g2p_model.last_kwargs["pad_token_id"] == 999
