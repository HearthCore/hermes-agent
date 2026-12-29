"""Plugin live voice engines: listed beside the built-ins, never chosen by ``auto``, and
unavailable (not replaced) when the plugin is missing or broken."""

from __future__ import annotations

import pytest

from agent.realtime_voice import registry
from agent.realtime_voice.provider import RealtimeVoiceProvider
from speech.voice import live_engines
from speech.voice.live_engines import LiveSessionRequest, create_live_session, resolve_voice_live_status


class _Vox(RealtimeVoiceProvider):
    name = "vox"
    display_name = "Local Live Voice"
    ready = True
    offers: list = []

    def is_available(self):
        return self.ready

    def live_status(self):
        return {"voice": "nova", "voices": [{"id": "nova"}, {"name": "no id"}],
                "voice_key": "plugins.entries.vox.settings.live_voice"}

    def create_session(self, sdp_offer, history=None):
        self.offers.append((sdp_offer, history))
        return {"session": {"id": "s1"}, "transport": {"type": "webrtc", "sdp": "answer"}}


@pytest.fixture
def vox(monkeypatch):
    provider = _Vox()
    provider.offers = []
    monkeypatch.setattr(live_engines, "plugin_engines", lambda: {"plugin:vox": provider})
    monkeypatch.setattr(live_engines, "provider_for", lambda mode: provider if mode == "plugin:vox" else None)
    return provider


def test_a_plugin_engine_is_listed_with_its_voices(vox):
    status = resolve_voice_live_status({"voice_chat_mode": "plugin:vox"})

    assert status["mode"] == "plugin:vox" and status["available"] is True
    engine = status["engines"]["plugin:vox"]
    assert engine["label"] == "Local Live Voice"
    assert engine["transport"] == live_engines.PLUGIN_TRANSPORT
    assert engine["voices"] == [{"id": "nova", "name": "nova"}]
    assert engine["voice_key"] == "plugins.entries.vox.settings.live_voice"
    assert "plugin:vox" in live_engines.voice_chat_modes()


def test_auto_never_picks_a_plugin_engine(vox):
    status = resolve_voice_live_status({"voice_chat_mode": "auto"})

    assert "plugin:vox" not in status["auto_candidates"] and status["mode"] != "plugin:vox"


def test_a_plugin_may_only_name_its_own_voice_key(vox, monkeypatch):
    monkeypatch.setattr(vox, "live_status", lambda: {"voice_key": "plugins.entries.other.settings.x"})

    assert resolve_voice_live_status({})["engines"]["plugin:vox"]["voice_key"] == ""


def test_a_broken_plugin_is_unavailable_and_the_others_stay(vox, monkeypatch):
    def boom():
        raise OSError("down")

    monkeypatch.setattr(vox, "live_status", boom)
    status = resolve_voice_live_status({"voice_chat_mode": "plugin:vox"})

    assert status["available"] is False and "gpt-live" in status["engines"]


def test_a_missing_plugin_keeps_the_choice_and_says_so():
    status = resolve_voice_live_status({"voice_chat_mode": "plugin:gone"})

    assert status["mode"] == "plugin:gone" and status["available"] is False


def test_a_session_goes_to_the_plugin(vox):
    result = create_live_session(LiveSessionRequest(engine="plugin:vox", sdp="offer"))

    assert result["engine"] == "plugin:vox" and result["transport"]["sdp"] == "answer"
    assert vox.offers[0][0] == "offer"


def test_a_session_without_an_offer_is_refused(vox):
    with pytest.raises(ValueError):
        create_live_session(LiveSessionRequest(engine="plugin:vox", sdp=" "))


def test_the_registry_namespace_is_the_plugin_id():
    assert registry.provider_for("gpt-live") is None
    assert registry.provider_for("plugin:Bad Name") is None


def test_a_plugin_that_takes_it_is_told_which_chat_the_call_started_from(vox, monkeypatch):
    seen = []

    def create_session(sdp_offer, history=None, session_id=""):
        seen.append(session_id)
        return {"session": {"id": "s1"}, "transport": {"type": "webrtc", "sdp": "answer"}}

    monkeypatch.setattr(vox, "create_session", create_session)
    create_live_session(LiveSessionRequest(engine="plugin:vox", sdp="offer", chat_session_id="chat-1"))
    create_live_session(LiveSessionRequest(engine="plugin:vox", sdp="offer"))

    assert seen == ["chat-1", ""]


def test_a_plugin_with_the_older_signature_still_gets_its_session(vox):
    result = create_live_session(LiveSessionRequest(engine="plugin:vox", sdp="offer", chat_session_id="chat-1"))

    assert result["transport"]["sdp"] == "answer" and vox.offers == [("offer", None)]
